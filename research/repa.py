"""Utterance-level alignment for WenetSpeech4TTS and frozen ChipLM."""
from pathlib import Path
import json
import tarfile

import torch
from torch import nn
import torch.nn.functional as F

from codon.data.audio import load_audio


class ChipTeacher:
    def __init__(self, checkpoint, tokenizer, device):
        from codon.pipeline.base import PipelinePhase
        from codon.utils.tokens import PackedTokenizer
        from start.build_decoder import ChipLM

        self.tokenizer = PackedTokenizer().load(str(tokenizer))
        self.tokenizer.ensure_escape()
        with torch.serialization.safe_globals([PipelinePhase]):
            state = torch.load(checkpoint, map_location="cpu", mmap=True,
                               weights_only=True)["payload"]["model"]
        self.model = ChipLM(vocab_size=self.tokenizer.vocab_size)
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).to(device).eval()
        self.width = self.model.token_emb.embedding_dim
        self.device = device
        self.layer = -1
        self.bank = {}

    @torch.no_grad()
    def calibrate(self, dataset, size=64):
        import random
        indices = random.Random(37).sample(range(len(dataset)), min(len(dataset), size * 2))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(37)
            for index in indices:
                text = dataset[index]["text"]
                if text and text not in self.bank:
                    self.bank[text] = self(text)
                if len(self.bank) == size:
                    break
        if len(self.bank) < 2:
            raise ValueError("Need at least two distinct transcripts")
        self.center = torch.cat(list(self.bank.values())).mean(0, keepdim=True)

    def state_dict(self):
        return {"center": self.center, "bank": self.bank, "layer": self.layer}

    def load_state_dict(self, state):
        if state["layer"] != self.layer:
            raise ValueError("ChipLM layer changed on resume")
        self.center = state["center"].to(self.device)
        self.bank = {text: v.to(self.device) for text, v in state["bank"].items()}

    @torch.no_grad()
    def __call__(self, text):
        ids = self.tokenizer.encode(text)
        if not ids or len(ids) > 2048:
            raise ValueError("Expected 1 to 2048 ChipLM tokens")
        tokens = torch.tensor([ids], device=self.device)
        features = []
        def capture(module, inputs, output):
            h = output.output
            features.append(h.float().mean(1))
        handle = self.model.decoder.layers[self.layer].register_forward_hook(capture)
        try:
            self.model(tokens, return_last_hidden=True)
        finally:
            handle.remove()
        return features[0]


def transcript_cache(archive):
    cache = archive.parent / ".codon_cache" / (archive.name + ".transcripts.json")
    if cache.exists():
        return json.loads(cache.read_text("utf8"))
    entries = {}
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream:
            if member.isfile() and member.name.endswith(".txt") and member.size < 65536:
                entries[Path(member.name).stem] = stream.extractfile(member).read().decode("utf8").strip()
    cache.parent.mkdir(exist_ok=True)
    temp = cache.with_suffix(".tmp")
    temp.write_text(json.dumps(entries, ensure_ascii=False), "utf8")
    temp.replace(cache)
    return entries


def parse_record(key, record):
    import re
    first, _, rest = record.partition("\n")
    uid, _, text = first.partition("\t")
    chars = "".join(re.findall(r"[一-鿿]", text))
    if key != uid or not chars or any(c.isalnum() and c not in chars for c in text):
        return None
    try:
        spans = json.loads(rest)
        if len(spans) != len(chars) or any(not (0 <= a < b) for a, b in spans):
            return None
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            return None
    except (ValueError, TypeError):
        return None
    return chars, spans


class WenetPairs(torch.utils.data.Dataset):
    def __init__(self, args):
        root = Path(args.data)
        self.rate = args.sample_rate
        self.size = round(self.rate * args.duration)
        self.random_crop = args.random_crop
        self.rows = []
        for archive in sorted(root.glob("WenetSpeech4TTS_Premium_*.tar.gz")):
            shard = archive.name.removesuffix(".tar.gz")
            folders = list((root / ".codon_cache" / "archives").glob(
                archive.name + "-*/" + shard + "/wavs"))
            if len(folders) != 1:
                raise ValueError(f"Expected one extracted AudioDataset cache for {shard}")
            entries = transcript_cache(archive)
            for wav in sorted(folders[0].glob("*.wav")):
                record = entries.get(wav.stem, "")
                if parse_record(wav.stem, record):
                    self.rows.append((wav, record))
        if not self.rows:
            raise ValueError("No matching timestamped Wenet WAV / text pairs found")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        wav, record = self.rows[index]
        chars, spans = parse_record(wav.stem, record)
        audio = load_audio(wav, sample_rate=self.rate)
        limit = max(0, audio.size(-1) - self.size)
        anchor = torch.randint(len(chars), ()).item() if self.random_crop else 0
        center = round(sum(spans[anchor]) * self.rate / 2000)
        start = min(limit, max(0, center - self.size // 2))
        end = min(start + self.size, audio.size(-1))
        text = "".join(c for c, (a, b) in zip(chars, spans)
                       if start * 1000 <= a * self.rate and b * self.rate <= end * 1000)
        clip = audio[:, start:end]
        return {"audio": F.pad(clip, (0, self.size - clip.size(-1))), "text": text}


def add_repa_options(parser):
    start = Path(__file__).resolve().parents[1] / "start"
    parser.add_argument("--teacher-layer", type=int, default=-1, help="1-based layer, -1 for last")
    parser.add_argument("--contrast-weight", type=float, default=0.0)
    parser.add_argument("--repa-weight", type=float, default=0.0)
    parser.add_argument("--teacher", default=str(start / "ckpt/chiplm-2048/final.pt"))
    parser.add_argument("--tokenizer", default=str(start / "tokenizer.ctok"))


def setup_teacher(model, args, device):
    if not 0 <= args.repa_weight < float("inf"):
        raise ValueError("Invalid REPA weight")
    if not 0 <= args.contrast_weight < float("inf"):
        raise ValueError("Invalid contrast weight")
    if not (args.repa_weight or args.contrast_weight):
        return None
    teacher = ChipTeacher(args.teacher, args.tokenizer, device)
    if args.teacher_layer != -1:
        if not 1 <= args.teacher_layer <= len(teacher.model.decoder.layers):
            raise ValueError("Invalid ChipLM layer")
        teacher.layer = args.teacher_layer - 1
    model.repa_head = nn.Linear(model.latent_dim, teacher.width, bias=False)
    return teacher


def semantic_losses(model, teacher, latent, texts):
    valid = [i for i, text in enumerate(texts) if text]
    if not valid:
        return latent.new_zeros(()), latent.new_zeros(())
    with torch.autocast(device_type=latent.device.type, enabled=False):
        positives = [texts[i] for i in valid]
        candidates = dict(teacher.bank)
        for text in positives:
            if text not in candidates:
                candidates[text] = teacher(text)
        lookup = {text: i for i, text in enumerate(candidates)}
        labels = torch.tensor([lookup[text] for text in positives], device=latent.device)
        keys = F.normalize(torch.cat(list(candidates.values())) - teacher.center)
        query = F.normalize(model.repa_head(latent[valid].float().mean(-1)))
        logits = query @ keys.T
        cosine = 1 - logits.gather(1, labels[:, None]).mean()
        contrast = F.cross_entropy(logits / 0.1, labels)
        # FIFO negatives also work with one utterance per microbatch.
        for text in positives:
            if text not in teacher.bank:
                teacher.bank.pop(next(iter(teacher.bank)))
                teacher.bank[text] = candidates[text]
        return cosine, contrast


def training_losses(model, teacher, latent, texts, args, scale):
    from research.losses import variance_loss
    losses = {}
    if scale and args.variance_weight:
        losses["loss/variance"] = scale * args.variance_weight * variance_loss(latent)
    if scale and teacher is not None:
        cosine, contrast = semantic_losses(model, teacher, latent, texts)
        losses["loss/repa"] = scale * args.repa_weight * cosine
        losses["loss/contrast"] = scale * args.contrast_weight * contrast
    return losses
