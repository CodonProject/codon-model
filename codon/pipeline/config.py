'''
Shared ``@configclass`` mixins for the codon training pipelines.

The pretrain / SFT / DPO / GRPO configs all expose the same training fields
under the same names.  The mixins below hold those common fields in one place:

    @configclass
    class PretrainConfig(CompileMixin, CheckpointMixin, OptimizerMixin):
        ...

    @configclass
    class SFTConfig(CompileMixin, CheckpointMixin, OptimizerMixin):
        ...

    @configclass
    class DPOConfig(OptimizerMixin, RLCompileMixin):
        ...

    @configclass
    class GRPOConfig(OptimizerMixin, RLCompileMixin):
        ...

All fields keep their historical flat names and defaults on the pipeline
config classes (``config.distributed_optimizer``, ``config.compile_mode`` ...),
so existing pipelines and YAML/JSON files keep working unchanged.  Pipelines
with their own defaults for a shared field (e.g. ``compiled`` or
``learning_rate``) still declare that field in the subclass.
'''
from typing import Optional

from codon.config import field, configclass

__all__ = [
    'OptimizerMixin',
    'CompileMixin',
    'CheckpointMixin',
    'RLCompileMixin',
]


@configclass
class OptimizerMixin:
    '''Optimizer switches shared by pretrain, SFT, DPO and GRPO.'''
    distributed_optimizer: bool = field(
        default=False,
        description='ZeRO-1: shard dense optimizer state across the initialized torch.distributed process group.',
    )
    optimizer_fused: Optional[bool] = field(
        default=None,
        description='Fused CUDA AdamW; None = auto (on when all params are on CUDA), False = off.',
    )


@configclass
class CompileMixin:
    '''Compile, memory and cross-entropy switches shared by pretrain and SFT.'''
    compile_step: bool = field(
        default=False,
        description='Hand "forward + loss + backward" to torch.compile (instead of compiling the model forward only).',
    )
    compile_mode: str = field(
        default='default',
        description="torch.compile mode: 'default' | 'reduce-overhead' | 'max-autotune' | 'auto'.",
    )
    gradient_checkpointing: Optional[bool] = field(
        default=None,
        description='Recompute decoder layers in backward; None = auto on CUDA when estimated memory exceeds the free budget.',
    )
    ce_chunk_size: Optional[int] = field(
        default=None,
        description='Token-chunked cross entropy; None = auto, 0 = force off, >0 = fixed token chunk.',
    )
    fused_linear_ce: Optional[bool] = field(
        default=None,
        description='Fused linear cross-entropy; None = auto (CUDA on supported models), False = off, True = force on.',
    )
    prefetch_batches: Optional[int] = field(
        default=None,
        description='Background batch prefetch depth; None = auto (2 on CUDA, 0 on CPU), 0 = disabled.',
    )


@configclass
class CheckpointMixin:
    '''Checkpoint cadence shared by pretrain and SFT.'''
    save_every_steps: int = field(default=2000)
    keep_last: int = field(default=3)
    stream_shards: bool = field(
        default=False,
        description='Streaming sharded checkpoints written by the background saver when saving.',
    )


@configclass
class RLCompileMixin:
    '''Compile and memory switches shared by DPO and GRPO.'''
    compile_ref: bool = field(
        default=True,
        description='Compile the reference branch on CUDA.',
    )
    use_gradient_checkpointing: bool = field(default=True)
    disable_dropout: bool = field(default=True)
