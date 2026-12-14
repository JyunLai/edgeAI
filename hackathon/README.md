# KV Cache Compression Hackathon

A KV cache compression project for **Qwen3-8B**, developed collaboratively with teammates and further explored through additional experiments.

## Project Overview

The goal of this project is to reduce the storage cost of Transformer key-value (KV) caches while preserving model performance. The final submission combines token selection, transformed-space quantization, and entropy coding in a compact compression pipeline.

## Techniques

- **KVzip-based token selection:** Estimates token importance from reconstruction attention scores and retains the most useful context tokens.
- **Weighted PCA transformation:** Transforms key and value representations into calibrated spaces before quantization.
- **Per-layer quantization:** Uses layer-specific quantization steps to balance compression ratio and reconstruction quality.
- **Entropy coding:** Uses rANS coding, with Triton kernels for GPU-accelerated encoding and decoding operations.
- **Adaptive retention:** Adjusts the number of retained context tokens based on the estimated importance of each input.

## Final Results

The selected final implementation is **`final_v15b_k18t8`**.

| Evaluation | Samples | Compression Ratio | Performance |
|:--|--:|--:|--:|
| Holdout evaluation | 82 | 129.5× | 97.3 |
| Final pre-submission check | 54 | 129.7× | 97.8 |

The two rows refer to separate evaluation runs and should not be interpreted as the same test set.

## Repository Contents

```text
hackathon/
├── README.md
└── final_submission/
    ├── compress.py
    └── assets.pt
```

- **`final_submission/compress.py`** — Final KV cache compression and decompression implementation.
- **`final_submission/assets.pt`** — Precomputed transformation assets loaded by `compress.py` at runtime.

Keep `compress.py` and `assets.pt` in the same directory. The final submission requires both files.

## Notes

- The project was developed collaboratively with teammates; this repository preserves the selected final submission and its required assets.
- Intermediate experiments, model checkpoints, datasets, logs, and virtual environments are intentionally excluded.
