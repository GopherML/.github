# GopherML

![GopherML](billboard.webp)

**Pure-Go machine learning, tensor compute, ONNX graph execution, and LLM inference—engineered with zero Python or C++ runtime dependencies.**

GopherML builds deterministic, production-grade ML and AI runtimes natively in Go (`Go 1.27.3+`). Every repository is designed as an embeddable Go module first—scaling from portable `CGO_ENABLED=0` builds anywhere Go runs up to ARM64 NEON register-blocked SIMD and resident Apple Silicon Metal GPU execution.

---

## Core Repositories

| Repository | Layer | What It Does | Acceleration & Build Modes |
| :--- | :--- | :--- | :--- |
| [**`GopherML/neuralnetwork`**](https://github.com/GopherML/neuralnetwork) | **Compute & Training Core** | N-dimensional `tensor` & 2D `matrix` runtime; `Sequential` dense ANNs, `CHW` CNNs, `TF` RNNs, concurrent inference sessions, and explicit `gpu.Scope` Metal kernels | `purego`, ARM64 NEON / `amd64` SIMD, Apple Silicon Metal (`-tags=metal`) |
| [**`GopherML/onnx`**](https://github.com/GopherML/onnx) | **Graph Compiler & Runtime** | Go-native ONNX model loader, graph compiler, and inference execution engine | Pure Go + `neuralnetwork` SIMD/NEON tensor backend |
| [**`GopherML/llama`**](https://github.com/GopherML/llama) | **LLM Inference Runtime** | Native Go Llama inference engine with resident KV caching and quantized weight execution (`Q8_0`, `Q4_0`, `Q4_1`, `Float16`, `BFloat16`) | Multi-core ARM64 NEON CPU & resident Apple Silicon Metal GPU |
| [**`GopherML/bag`**](https://github.com/GopherML/bag) | **Classical NLP & CLI** | Naive Bayes Bag-of-Words (`BoW`) word/character n-gram text classifier with declarative YAML "BoW-as-code" training sets and `bag-cli` | Pure Go (`CGO_ENABLED=0`) library + standalone CLI |

---

## Which Package Do I Need?

- **Training neural networks in Go (ANN, CNN, RNN) or running raw N-D tensor / Metal GPU kernels** → Start with [`GopherML/neuralnetwork`](https://github.com/GopherML/neuralnetwork).
- **Running pre-trained models exported from PyTorch, TensorFlow, or scikit-learn** → Load and execute `.onnx` graphs with [`GopherML/onnx`](https://github.com/GopherML/onnx).
- **Running local Llama / GGUF-class generative LLM inference inside a Go service** → Use [`GopherML/llama`](https://github.com/GopherML/llama).
- **Fast, lightweight intent routing or text classification without neural model weights** → Define a YAML training set with [`GopherML/bag`](https://github.com/GopherML/bag).

---

## Engineering Principles

- **Zero Python, Zero C++ Runtime Tax**: No CGO bindings to LibTorch, ONNX Runtime C++, or Python bridges. Portable `CGO_ENABLED=0 -tags=purego` builds compile cleanly across standard Go targets.
- **Hardware-Sympathetic Acceleration**:
  - **CPU**: Baseline ARMv8.0 NEON register-blocked FMA microkernels, stack-packed cache tiling, multi-core work-stealing dispatch, and `amd64`/`arm64` SIMD kernels.
  - **Apple Silicon GPU**: Opt-in `-tags=metal` compute-encoder coalescing (`gpu.Scope`), `simdgroup_float8x8` tiled GEMM/Conv2D, resident KV-cached causal attention, and quantized/FP16 device weights.
- **Explicit Ownership & Concurrency Contracts**: Defensive copy-by-default constructors paired with explicit zero-copy `*Into` destination kernels, scoped dataset views, and goroutine-safe weight sharing (`NewInferenceSession`).
- **Deterministic & Self-Contained Verification**: Reproducible seeded initialization, zero-download synthetic test suites, and auditable hardware benchmark logs checked directly into each repository.
- **Agent- & Contributor-Ready Documentation**: Every repository documents explicit scope boundaries, zero-value invariants, build tags, and `AGENTS.md` / `STYLEGUIDE.md` conventions.

---

## Getting Started

All GopherML modules target **Go 1.27.3+** and install via standard Go tooling:

```sh
# Core tensor, neural network & Metal GPU compute engine
go get [github.com/GopherML/neuralnetwork](https://github.com/GopherML/neuralnetwork)

# Go-native ONNX runtime
go get [github.com/GopherML/onnx](https://github.com/GopherML/onnx)

# Llama LLM inference runtime
go get [github.com/GopherML/llama](https://github.com/GopherML/llama)

# Bag-of-Words classifier library & CLI
go get [github.com/GopherML/bag](https://github.com/GopherML/bag)
go install [github.com/GopherML/bag/bag-cli@latest](https://github.com/GopherML/bag/bag-cli@latest)
```

All GopherML open-source repositories are distributed under the **MIT License**.