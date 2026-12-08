---
title: 'Codon: A Lightweight PyTorch Toolbox for Research-Driven Model Prototyping'
tags:
  - Python
  - deep learning
  - PyTorch
  - transformers
  - mixture-of-experts
  - multimodal learning
  - research software
authors:
  - name: Yizhou Li
    orcid: 0009-0007-0924-4967
    affiliation: 1
  - name: Mingqi Jiang
    orcid: 0009-0003-9021-2065
    affiliation: 1
affiliations:
  - name: School of Artificial Intelligence, Hunan Vocational College of Science and Technology, Changsha, Hunan, China
    index: 1
date: 8 December 2026
bibliography: paper.bib
---

# Summary

`Codon` is a lightweight PyTorch [@paszke2019pytorch] toolbox for
research-driven prototyping of deep-learning models. It provides composable
building blocks for Transformer-style models — attention variants (multi-head,
grouped-query [@ainslie2023gqa], and KDA/GDN linear attention
[@kimiteam2025kimilinear; @yang2024gateddelta]), normalization layers, SwiGLU
MLPs [@shazeer2020glu], mixture-of-experts layers [@dai2024deepseekmoe], Fourier
positional encodings [@hua2025fope], hyper-connections [@zhu2024hyper], and
value residuals [@zhou2025valueresidual] — together with ready-to-use model
families ("motifs"), a training-pipeline template, quantization-aware training,
and an inference stack with KV caching, constrained JSON decoding, and an
OpenAI-compatible server.

The library is intentionally small and explicit: every module is a plain
`torch.nn.Module`, configuration is expressed with dataclasses, and
non-standard research operators — Engram n-gram memory tables
[@cheng2026engram], Riemannian manifold operations, bio-inspired learning rules,
causal spectral mixing [@gan2026caracal], and int4/int8 quantized layers
[@jacob2018quantization; @frantar2023gptq] — are integrated into the same
training, checkpointing, and generation path as conventional layers. The goal is
to shorten the distance between an algorithmic idea and a trainable, evaluated,
and deployable model, without the engineering boilerplate that usually
accompanies research prototypes.

Reference models trained with `Codon` are released under the Codon Project
organization on Hugging Face and ModelScope; for example, `MotifA1-SFT`
[@the_codon_project_2026] is a 105M-parameter bilingual causal language model
with dual-mode reasoning, built on this stack.

# Statement of need

Deep-learning research moves at a pace that frameworks do not: state-of-the-art
architectural ideas — grouped-query attention, mixture-of-experts routing,
multimodal tokenizers, quantized training, retrieval-style memory tables — are
published faster than established libraries absorb them. Researchers
consequently re-implement the same scaffolding (sharded data loaders, mixed
precision, gradient accumulation, checkpointing, generation loops) in every
project. The result is code that is hard to compare across experiments and
frequently impossible to reproduce.

`Codon` targets this gap for researchers who want to assemble custom models
quickly while keeping full control over the numerics. Its key contributions for
the research community are:

1. **Composable blocks instead of a fixed model zoo.** New attention,
   normalization, or routing ideas can be dropped into an existing decoder stack
   without forking the library.
2. **Research operators with production-quality plumbing.** Sparse Engram
   memory tables, quantized (int8 W8A8 and int4 W4A8) linear layers, and
   manifold-valued operations come with the same distributed, checkpointing, and
   serialization support as dense layers.
3. **A single training template shared by pretraining, supervised fine-tuning,
   and preference optimization.** Configuration, callbacks, checkpointing,
   resumption, and evaluation follow one contract, so results across experiments
   remain comparable.
4. **Inference utilities for evaluating prototypes.** KV-cache management
   (including a CUDA-graph decode path), constrained JSON sampling, and an
   OpenAI-compatible chat server make it possible to test a model the same day
   it trains.

The intended audience is graduate students and research engineers who prototype
language, multimodal, or vision models and who need a codebase small enough to
modify end-to-end. `Codon` is not a model hub and does not aim to replace
inference servers or full framework distributions; it is the assembly kit
between the two. Following the open-source research practice promoted by the
Journal of Open Source Software [@smith2018joss], the library is published with
an OSI-approved license, a reproducible test suite, and archived releases.

# State of the field

The PyTorch ecosystem already offers excellent infrastructure, but usually one
slice at a time. `transformers` [@wolf2020transformers] concentrates on model
definitions and pretrained weights; building blocks for attention and expert
routing are distributed across kernel libraries and research codebases such as
MegaBlocks [@gale2022megablocks]; large-scale distributed pretraining is covered
by systems such as Megatron Core with MoE parallel folding
[@liu2025parallelfolding]; and low-precision deployment is addressed by
quantization packages [@frantar2023gptq]. Research code written on top of these
tools typically stitches several of them together and re-implements the
surrounding training and evaluation loop.

`Codon` occupies the space between those projects. It favors breadth of
composable research primitives over a curated zoo of ready-made models, and it
treats training, quantization, and generation as one contract rather than as
separate tool chains. Where a mature kernel already exists, `Codon` uses it —
PyTorch scaled dot-product attention with FlashAttention-style kernels, grouped
matrix multiplication for mixture-of-experts, fused AdamW, and Triton kernels for
its own operators — and focuses on the glue that research prototypes need.

# Software design

The package is organized around a small set of base classes — `BasicModel`,
`BasicBlock`, `BasicOptimizer`, `BasicConfig`, `BasicPipeline`, and `BasicLoss` —
which establish consistent serialization (strict `safetensors` key handling),
parameter counting, seeding, and lifecycle semantics. Configuration objects are
dataclasses, so experiments are reproducible from a single printed config.

The architecture is layered:

- **`codon/block`** — neural building blocks: attention (`mha`, `gqa`, `kda`,
  `gdn`, and the K=V multiplexed variant [@kayyam2026qkv]), normalization
  (`RMSNorm`, zero-centered and adaptive variants), SwiGLU MLPs, dense and
  expert-parallel mixture-of-experts layers in the spirit of DeepSeekMoE and
  DeepSeek-V3 [@dai2024deepseekmoe; @deepseekai2024v3], hyper-connections
  [@zhu2024hyper], value residuals [@zhou2025valueresidual], and positional
  encodings (RoPE variants [@su2021roformer] and Fourier positional
  encodings [@hua2025fope]).
- **`codon/ops`** — research operators implemented with PyTorch and Triton:
  Engram n-gram memory tables [@cheng2026engram], Riemannian manifold
  operations, causal Fourier mixing [@gan2026caracal], gated delta-rule and
  state-space-duality attention [@yang2024gateddelta; @dao2024mamba2], and
  bio-inspired learning rules.
- **`codon/model`, `codon/motif`** — model families: dense causal decoders
  (`MotifA1`), mixture-of-experts decoders (`MotifA2`), a multimodal
  image/audio/action decoder (`MotifChord`), and vision autoencoders.
- **`codon/pipeline`** — training pipelines for pretraining, supervised
  fine-tuning (including parameter-efficient adaptation with LoRA
  [@hu2021lora] and DoRA [@liu2024dora]), and preference optimization
  (DPO/GRPO), including gradient accumulation, mixed precision, fused
  optimizers, gradient clipping, callbacks, checkpoint sharding, and
  resumption.
- **`codon/qat`** — quantization-aware training: int8 (W8A8) and int4 (W4A8)
  linear layers with packed weights and fused gate/up projection kernels.
- **`codon/utils`** — generation, KV caches, sampling, constrained decoding, and
  serving utilities.

Two design decisions shape the codebase. First, quantization and memory-table
layers expose the same module interface as their dense counterparts, so enabling
them does not change the training loop. Second, training steps are written so
that optional `torch.compile` and fused-optimizer paths can be enabled by
configuration and fall back gracefully when unavailable. The test suite (more
than 500 unit tests) covers numerical equivalence against reference
implementations, dtype behavior, checkpoint round-trips, and generation
correctness.

# Research impact statement

`Codon` underlies models that the Codon Project trains and releases publicly.
`MotifA1-SFT` — a 105M-parameter bilingual causal language model with dual-mode
reasoning — is archived on Hugging Face with its own DOI
[@the_codon_project_2026], and the accompanying base model, tokenizers, and
inference examples are published under the same organization on Hugging Face and
ModelScope.

Source code for this software is archived on Zenodo: the version reviewed here
is available under a version DOI [@codon2026zenodo], and an all-versions concept
DOI (`10.5281/zenodo.24973689`) always resolves to the latest release.

# AI usage disclosure

Generative AI tools were used in the development of this software and in the
preparation of this manuscript. The tool and model used, and the scope of their
use, were:

- **DeepSeek Harness** (an agentic coding CLI,
  <https://github.com/deepseek-ai/deepseek-harness>) driving the **DeepSeek 4.1
  Flash** model — optimising kernels and operators in `codon/block` and
  `codon/ops`, optimising the training and decoding pipelines in
  `codon/pipeline` and `codon/utils`, editing tests, documentation, and code
  comments, and drafting and copy-editing sections of this paper.

AI assistance was limited to the work described above. All architectural
decisions, experiments, numerical results, and final code were reviewed,
executed, and validated by the human authors, who take full responsibility for
the content.

# Acknowledgements

We thank the contributors and users of the Codon Project for discussions and
feedback. This work received no external funding, and the authors declare no
competing interests.

# References
