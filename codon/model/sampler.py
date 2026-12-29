from typing import Optional, TYPE_CHECKING
import torch
import torch.nn.functional as F
import copy

if TYPE_CHECKING:
    from codon.model.grammar import JSONConstraint


def apply_repetition_penalty(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    '''
    Applies a repetition penalty to tokens that have already appeared (vectorised implementation).

    Semantically identical to the element-wise version: when ``logits > 0`` divide by ``penalty``, otherwise multiply by
    ``penalty`` (0 stays 0). The real speed-up comes from building the
    ``[batch, vocab]`` hit mask with a single ``scatter_``, avoiding a GPU->CPU sync and scalar read/write per token.

    Args:
        logits (torch.Tensor): scores of shape ``[batch, vocab]``.
        input_ids (torch.Tensor): history tokens of shape ``[batch, seq]``.
        penalty (float): penalty factor (> 1 suppresses repetition).

    Returns:
        torch.Tensor: a penalised copy (the input is not modified).
    '''
    if penalty == 1.0:
        return logits
    if logits.dim() == 2 and input_ids.dim() == 2:
        vocab = logits.size(-1)
        ids = input_ids.to(device=logits.device, dtype=torch.long)
        hits = torch.zeros(logits.shape, dtype=torch.bool, device=logits.device)
        hits.scatter_(1, ids.clamp(min=0, max=vocab - 1), True)
        # Equivalent to the element-wise version: positives are divided by the penalty, negatives multiplied by it (0 stays 0).
        factor = torch.where(logits >= 0, 1.0 / penalty, penalty)
        return torch.where(hits, logits * factor, logits)

    # Non-2D inputs fall back to the element-wise implementation (historical behaviour).
    out = logits.clone()
    for i in range(out.shape[0]):
        for token_id in torch.unique(input_ids[i]):
            val = out[i, token_id]
            if val > 0:
                out[i, token_id] = val / penalty
            else:
                out[i, token_id] = val * penalty
    return out


class Sampler:
    '''
    Sampler: repetition penalty + temperature + top-k / top-p truncation, plus optional grammar-constrained sampling.

    ## Grammar constraint (forced JSON)

    `constraint` is an object that constrains decoding step by step; it must provide three methods:

        mask_logits(logits)   -> Tensor     set the tokens not allowed at this step to -inf
        apply_forcing(tokens) -> Tensor     force that row's token to eos once the result is complete
        advance(tokens)       -> None       record the token sampled at this step and advance the state

    `codon.model.grammar.JSONConstraint` is such an object (forced JSON / JSON Schema).
    The constraint takes effect before top-k / top-p / softmax, so forbidden tokens can never be sampled.

    Attributes:
        temperature (float): sampling temperature.
        top_k (Optional[int]): top-k truncation.
        top_p (Optional[float]): nucleus truncation.
        repetition_penalty (float): repetition penalty factor; 1.0 disables it.
        constraint (Optional[JSONConstraint]): grammar constraint; None means free sampling.
    '''

    def __init__(
        self,
        temperature: float = 0.7,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.15,
        constraint: Optional['JSONConstraint'] = None,
    ) -> None:
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.constraint = constraint

    def with_constraint(
        self,
        constraint: Optional['JSONConstraint'],
        eos_token_id: Optional[int] = None,
    ) -> 'Sampler':
        '''
        Return a copy of the sampler bound to a grammar constraint (self is not modified).

        Args:
            constraint (JSONConstraint, optional): constraint object; None unbinds it.
            eos_token_id (int, optional): overrides the forced end token of the constraint.

        Returns:
            Sampler: a new sampler bound to the constraint.
        '''
        bound = copy.copy(self)
        bound.constraint = constraint
        if constraint is not None and eos_token_id is not None:
            constraint.eos_token_id = int(eos_token_id)
        return bound

    @torch.no_grad()
    def __call__(self, logits: torch.Tensor, input_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''
        Args:
            logits (torch.Tensor): [batch_size, vocab_size]
            input_ids (torch.Tensor, optional): token ids [batch_size, seq_len]
        '''
        # 0. Repetition Penalty
        # Vectorised implementation: the old one read and wrote single scalars per sample and per token, syncing GPU->CPU once per token,
        # which took close to 2 seconds per call when decoding long contexts (history 2048, batch 8). Now it is a single table-wide `where`.
        if self.repetition_penalty != 1.0 and input_ids is not None:
            logits = apply_repetition_penalty(logits, input_ids, self.repetition_penalty)

        # 1. Temperature
        if self.temperature != 1.0:
            temp = max(self.temperature, 1e-5)
            logits = logits / temp

        # 2. Grammar constraint (must come before top-k / top-p / softmax)
        if self.constraint is not None:
            logits = self.constraint.mask_logits(logits)

        # Greedy fast path: top_k=1 always selects the argmax, so the top-k
        # threshold, top-p sort and softmax+multinomial are pure overhead.
        if self.top_k == 1:
            next_token = logits.argmax(dim=-1, keepdim=True)
            if self.constraint is not None:
                next_token = self.constraint.apply_forcing(next_token)
                self.constraint.advance(next_token)
            return next_token

        # 3. Top-K
        if self.top_k is not None and self.top_k > 0:
            top_k = min(self.top_k, logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits = logits.masked_fill(indices_to_remove, float('-inf'))

        # 4. Top-P
        if self.top_p is not None and 0.0 < self.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            sorted_indices_to_remove = cumulative_probs > self.top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
            indices_to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
            logits = logits.masked_fill(indices_to_remove, float('-inf'))

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        # 5. Complete result -> force eos; and advance the constraint state
        if self.constraint is not None:
            next_token = self.constraint.apply_forcing(next_token)
            self.constraint.advance(next_token)

        return next_token
