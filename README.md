# Edge AI Coursework and Projects

A collection of selected source code and notebooks from Edge AI coursework and a KV cache compression hackathon.

## Projects

### Lab 0 — Seismic Machine Learning
A notebook-based project on machine learning applications for seismic data.

### Lab 1 — CUDA SGEMM
CUDA implementation and optimization of single-precision matrix multiplication, including naive, coalesced, shared-memory, and register-based approaches.

### Lab 2 — Quantization
Experiments with model quantization, including MXFP4, MXFP6, and AdaptQuant.

### Lab 3 — KV Cache Compression
KV cache profiling and compression experiments, including custom token selection and compression methods.

### Lab 4 — GPU Optimization
Experiments involving GPU performance analysis and speculative decoding.

### Hackathon — KV Cache Compression
A selected final implementation for Qwen3-8B KV cache compression. See [Hackathon README](hackathon/README.md) for techniques and evaluation results.

## Repository Structure

```text
edgeAI/
├── Lab0/
├── lab1/
├── lab2/
├── lab3/
├── lab4/
└── hackathon/
```

## Notes

This repository keeps selected source code and notebooks. Datasets, model checkpoints (except the required Hackathon asset), experiment outputs, reports, and virtual environments are intentionally excluded.

Some projects require external libraries, datasets, or pretrained models that are not included in this repository.
