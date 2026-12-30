# Contributing to Codon

Thanks for your interest in Codon! This document explains how to set up a
development environment, run the test suite, and prepare a change for review.

## Ways to contribute

- **Bug reports** — open an issue with the reproduction details listed below.
- **Feature ideas / design discussion** — open an issue first when the change
  touches a public API, a model configuration, or the checkpoint format, so the
  interface can be agreed on before code is written.
- **Pull requests** — bug fixes, new building blocks, kernels, datasets, tests,
  and documentation are all welcome.

## Development setup

Codon targets Python 3.10+ and PyTorch 2.0+. CUDA is optional: the library and
the majority of the tests run on CPU.

```bash
git clone https://github.com/CodonProject/codon-model.git
cd codon-model
pip install -r requirements.txt
pip install -e .
```

On Windows, set `PYTHONUTF8=1` before running anything that compiles kernels —
PyTorch's inductor backend reads template files as UTF-8 and fails under the
default GBK code page. Kernels that go through Triton/inductor also need the
MSVC toolchain; run the test shell through `vcvars64.bat` if `cl.exe` cannot
find `crtdbg.h`.

## Running the tests

On Windows use `./test/run_windows.ps1 -q` or `python -X utf8 -m pytest -q`.
This lets TorchInductor read UTF-8 templates under a non-UTF-8 system locale.

```bash
python -m pytest test -q                      # full suite
python -m pytest test/test_attention.py -q    # one module while iterating
python -m pytest test -q -k "not compile"     # skip Triton/compile tests
```

Tests that require CUDA, Triton, or network access skip themselves when the
environment cannot provide them; a local run that reports skips is expected.
Before opening a pull request, run the full suite and mention the summary line
(passed / skipped / failed) in the PR description.

## Code style

- 4-space indentation, no tabs; keep lines reasonably short.
- **English comments and docstrings.** Identifiers, log messages, and error
  messages are English too.
- Type hints on public functions, methods, and constructors.
- Imports at the top of the module; avoid new heavy runtime dependencies
  without discussing them in an issue first.
- Library code raises exceptions with actionable messages instead of printing
  and continuing.
- When a numerical behaviour matters, state the tolerance and explain why in a
  short comment.

## Where things live

The package mirrors the `docs/` tree, so a file's location usually tells you
where its documentation lives:

| Path | Contents |
| --- | --- |
| `codon/block/` | Layers: attention variants, normalization, MLP, MoE, position encodings, hyper-connections, value residuals |
| `codon/ops/` | Kernels and fused operations (Triton/CUDA, attention, CV, retrieval) with torch fallbacks |
| `codon/model/` | Model families, KV caches, sampler, output types |
| `codon/pipeline/` | Training pipelines (pretrain, SFT, DPO, GRPO) and lifecycle callbacks |
| `codon/data/` | Datasets and token-stream helpers |
| `codon/qat/` | Quantization-aware training (int8 W8A8, int4 W4A8) |
| `codon/utils/` | Generation, sessions, media, serving, logging |
| `test/` | One test module per library module (`test/test_<module>.py`) |
| `docs/` | Per-module documentation (`docs/<module>.md`) |

## Adding a block, kernel, or model

1. **Write the reference first.** A plain PyTorch implementation makes the
   intended math explicit and gives tests something to compare against.
2. **Test numerical equivalence.** Compare the optimized/production path with
   the reference for CPU, fp32, fp16/bf16, and — where relevant — with the KV
   cache and the backward pass. State the tolerance (`atol` / `rtol`).
3. **Keep a fallback.** Kernels must degrade to torch when Triton is
   unavailable or the shape hits a slow case, and the test suite must still
   pass on CPU.
4. **Update the docs and the tests together.** A new module needs an entry in
   `docs/` describing its contract, parameters, and measured behaviour.
5. **Do not change the checkpoint format silently.** If parameter names or
   shapes change, note it in the PR and update the conversion/loading code.

## Pull request checklist

- Branch off `main` and name the branch `feat/…`, `fix/…`, `docs/…`, or `test/…`.
- Keep the PR focused on one logical change; describe the motivation and the
  approach in the description.
- Tests pass locally (`python -m pytest test -q`) and the summary is pasted in
  the PR.
- Documentation is updated for any user-visible change.
- No large binaries, datasets, tokenizer archives, or model weights are
  committed; use the project's release channels instead.
- If AI tools helped write the change, say so in the PR and confirm that you
  have reviewed and tested the result.

## Reporting bugs

Please include:

- the commit hash or version (`python -c "import codon; print(codon.__version__)"`),
- Python, PyTorch, and CUDA versions (`python -V`,
  `python -c "import torch; print(torch.__version__, torch.version.cuda)"`),
- the platform (OS, GPU model),
- a minimal reproduction script,
- the full traceback, and
- the expected versus observed behaviour.

## Code of conduct

Be respectful and constructive. We follow the
[Contributor Covenant](https://www.contributor-covenant.org/version/2/1/code_of_conduct/);
please report unacceptable behaviour to the maintainers.

## License

By contributing you agree that your contributions are licensed under the
Apache License 2.0, the same license as the project.
