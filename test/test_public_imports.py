"""Exercise imports in fresh processes so test order cannot hide cycles."""
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


def run_python(source):
    subprocess.run(
        [sys.executable, "-X", "utf8", "-c", dedent(source)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_root_has_no_heavy_imports_or_stdio_changes():
    run_python("""
        import os, sys
        before = set(sys.modules)
        encoding = sys.stdout.encoding
        os.environ['PYTHONIOENCODING'] = 'ascii'
        import codon
        import codon.block
        import codon.ops
        assert 'BasicModel' in dir(codon)
        assert 'Stack' in dir(codon.block)
        assert 'apply_attention' in dir(codon.ops)
        assert not ({'torch', 'pandas', 'numba', 'triton'} & (set(sys.modules) - before))
        assert os.environ['PYTHONIOENCODING'] == 'ascii'
        assert sys.stdout.encoding == encoding
        assert not hasattr(codon, 'missing_symbol')
    """)


def test_minimal_model_import():
    run_python("""
        import sys
        from codon import BasicModel
        from codon.block import RMSNorm, Stack
        from codon.block.norm import RMSNorm as Direct
        assert RMSNorm is Direct
        assert issubclass(Stack, BasicModel)
        assert not {'codon.pipeline', 'codon.optim', 'codon.block.vae',
                    'codon.ops.cv', 'codon.builtin.repo', 'codon.utils.tokens',
                    'codon.utils.media', 'codon.utils.info'} & sys.modules.keys()
    """)


@pytest.mark.parametrize("first", ["codon.pipeline.base", "codon.optim"])
def test_public_exports(first):
    run_python(f"""
        import {first}
        import codon.block, codon.ops
        from codon import *
        assert optim is codon.optim
        for module in (codon, codon.block, codon.ops, codon.utils):
            for name in module.__all__:
                assert name in dir(module)
                assert getattr(module, name) is getattr(module, name)
    """)


def test_stack_on_meta_and_cpu():
    import torch
    from codon.block import RMSNorm, Stack

    for device in ("meta", "cpu"):
        with torch.device(device):
            model = Stack([torch.nn.Linear(32, 32) for _ in range(3)], final_norm=RMSNorm(32))
            result = model(torch.randn(2, 8, 32)).output
            assert result.shape == (2, 8, 32)
            assert model.count_params() == 3200
            assert model.memory_footprint.parameters_bytes == 3200 * torch.empty(()).element_size()
            if device == "cpu":
                result.square().mean().backward()
                assert all(p.grad is not None for p in model.parameters())


def test_annotations_resolve_for_introspection():
    from typing import get_type_hints

    from codon.block.transformer.encoder import TransformerEncoder
    from codon.data.archive import extract_archive, read_manifest_entries

    assert "config" in get_type_hints(TransformerEncoder.__init__)
    assert "cache_dir" in get_type_hints(extract_archive)
    assert "path" in get_type_hints(read_manifest_entries)


def test_layers_can_be_constructed_without_manual_ids():
    from codon.impl.whisper_tiny import WhisperEncoderLayer
    from codon.motif.chord.config import MotifChordConfig
    from codon.motif.chord.decoder import HybridDecoder

    config = MotifChordConfig(model_dim=64, num_heads=4, num_kv_heads=2)
    assert WhisperEncoderLayer(32, 4, 64).idx
    assert HybridDecoder(config, "gqa").idx
    assert HybridDecoder(config, "gqa", idx=0).idx == "0"
