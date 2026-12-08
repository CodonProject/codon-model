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
  - name: Aiden <!-- TODO: full author name as it should appear in the paper -->
    orcid: 0000-0000-0000-0000 <!-- TODO: ORCID iD -->
    affiliation: 1
affiliations:
  - name: Independent Researcher <!-- TODO: institution / department -->
    index: 1
date: 8 December 2026
bibliography: paper.bib
---

# Summary

`Codon` is a lightweight PyTorch toolbox for research-driven deep-learning
prototyping. It provides composable building blocks for Transformer-style
models — attention variants (multi-head, grouped-query, and KDA/GDN linear
attention), normalization layers, SwiGLU MLPs, mixture-of-experts layers,
positional encodings, hyper-connections, and value residuals — together with
ready-to-use model families ("motifs"), a training-pipeline template, quantized
training (QAT), and an inference stack with KV caching, constrained JSON
decoding, and an OpenAI-compatible server.

The library is intentionally small and explicit: every module is a plain
`torch.nn.Module`, configuration is expressed with dataclasses, and non-standard
research operators (Engram n-gram memory tables, Riemannian manifold operations,
bio-inspired learning rules, int4/int8 quantized layers) are integrated into the
same training, checkpointing, and generation path as conventional layers. The
goal is to shorten the distance between an algorithmic idea and a trainable,
evaluated, and deployable model, without the engineering boilerplate that
usually accompanies research prototypes.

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
between the two.

# State of the field

The PyTorch ecosystem already offers excellent infrastructure, but usually one
slice at a time. `transformers` [@wolf2020transformers] concentrates on model
definitions and pretrained weights; `timm` specializes in vision backbones;
`torchtitan` targets large-scale distributed pretraining; kernel libraries such
as FlashAttention provide optimized primitives; and MoE-specific packages
[@gale2022megablocks] cover expert computation. Research code written on top of
these tools typically stitches several of them together and re-implements the
surrounding training and evaluation loop.

`Codon` occupies the space between those projects. It favors breadth of
composable research primitives over a curated zoo of ready-made models, and it
treats training, quantization, and generation as one contract rather than as
separate tool chains. Where a mature kernel already exists, `Codon` uses it
(for example PyTorch SDPA/flash attention, grouped matrix multiplication for
mixture-of-experts, and fused AdamW), and focuses on the glue that research
prototypes need.

# Software design

The package is organized around a small set of base classes — `BasicModel`,
`BasicBlock`, `BasicOptimizer`, `BasicConfig`, `BasicPipeline`, and `BasicLoss` —
which establish consistent serialization (strict `safetensors` key handling),
parameter counting, seeding, and lifecycle semantics. Configuration objects are
dataclasses, so experiments are reproducible from a single printed config.

The architecture is layered:

- **`codon/block`** — neural building blocks: attention (`mha`, `gqa`, `kda`,
  `gdn`), normalization (`RMSNorm`, zero-centered and adaptive variants),
  SwiGLU MLPs, dense and expert-parallel mixture-of-experts layers,
  hyper-connections, value residuals, and positional encodings.
- **`codon/ops`** — research operators implemented with PyTorch and Triton:
  Engram n-gram memory tables, Riemannian manifold operations, causal Fourier
  mixing, and bio-inspired learning rules.
- **`codon/model`, `codon/motif`** — model families: dense causal decoders
  (`MotifA1`), mixture-of-experts decoders (`MotifA2`), a multimodal
  image/audio/action decoder (`MotifChord`), and vision autoencoders.
- **`codon/pipeline`** — training pipelines for pretraining, supervised
  fine-tuning, and preference optimization (DPO/GRPO), including gradient
  accumulation, mixed precision, fused optimizers, gradient clipping, callbacks,
  checkpoint sharding, and resumption.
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

<!-- TODO: Replace the placeholders below with concrete evidence. -->
`Codon` is used by the authors in ongoing work on ... (papers, preprints, or
theses that use the software, with links/DOIs). External adoption: ...
(independent groups, course materials, or integrations).

# AI usage disclosure

Generative AI tools were used during the development of this software and in
the preparation of this manuscript. Specifically, an AI coding assistant was
used for code refactoring, documentation, and comment editing, and for drafting
and copy-editing parts of the text of this paper. All architectural decisions,
experiments, numerical results, and final code were reviewed, executed, and
validated by the human authors, who take full responsibility for the content.

# Acknowledgements

<!-- TODO: funding sources, collaborators, reviewers. -->
We thank ... for discussions and feedback.

# References
