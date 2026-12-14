
"""
Part 1.3: Profile KV cache sizes for four models sequentially.

Each model is downloaded into a temporary cache directory.
After profiling, the model cache is deleted to save disk space.

Results are saved incrementally to:
    part1/kv_cache_measurements.json

Final plot:
    part1/kv_cache_size.png
"""

import sys
import json
import gc
import tempfile
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DEVICE, DTYPE, MiB, cache_nbytes, free, print_gpu

PROFILE_MODELS = [
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2b",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
]

SEQ_LENS = [1024, 2048, 4096, 8192]
CHUNK = 1024


def head_dim_of(cfg):
    return getattr(cfg, "head_dim", None) or (
        cfg.hidden_size // cfg.num_attention_heads
    )


def save_measurements(path, measured):
    """Save completed measurements incrementally."""
    with open(path, "w") as f:
        json.dump(measured, f, indent=2)


def load_measurements(path):
    """Load previous measurements to support resuming."""
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {}


def profile_one_model(name, temporary_cache):
    """Download and profile one model."""

    print(f"\n{'=' * 70}")
    print(f"Profiling: {name}")
    print(f"{'=' * 70}")

    model = AutoModelForCausalLM.from_pretrained(
        name,
        dtype=DTYPE,
        device_map=DEVICE,
        cache_dir=str(temporary_cache),
    ).eval()

    cfg = model.config

    print(
        f"  config: num_hidden_layers={cfg.num_hidden_layers}, "
        f"num_attention_heads={cfg.num_attention_heads}, "
        f"num_key_value_heads={cfg.num_key_value_heads}, "
        f"head_dim={head_dim_of(cfg)}"
    )

    results = {}

    for seq_len in SEQ_LENS:
        print(f"  Measuring sequence length: {seq_len}")

        ids = torch.randint(
            0,
            cfg.vocab_size,
            (1, seq_len),
            device=DEVICE,
        )

        cache = DynamicCache()

        with torch.no_grad():
            for start in range(0, seq_len, CHUNK):
                model.model(
                    input_ids=ids[:, start:start + CHUNK],
                    past_key_values=cache,
                )

        results[str(seq_len)] = cache_nbytes(cache)

        if seq_len == SEQ_LENS[0]:
            print(
                f"  cache shape: "
                f"keys {tuple(cache.layers[0].keys.shape)}, "
                f"values {tuple(cache.layers[0].values.shape)}"
            )
            print(f"  dtype: {cache.layers[0].keys.dtype}")
            print(
                f"  measured KV cache size: "
                f"{results[str(seq_len)] / MiB:.1f} MiB"
            )

        del cache, ids

    del model
    gc.collect()
    free()

    return results


def plot_results(measured):
    """Plot all completed model measurements."""

    plt.figure(figsize=(7, 5))

    for name in PROFILE_MODELS:
        if name not in measured:
            print(f"Warning: missing measurements for {name}")
            continue

        values = [
            measured[name][str(n)] / MiB
            for n in SEQ_LENS
        ]

        plt.plot(
            SEQ_LENS,
            values,
            "o-",
            label=name.split("/")[-1],
        )

    plt.xlabel("sequence length (tokens)")
    plt.ylabel("KV cache (MiB)")
    plt.title("Measured KV cache size (float16, batch=1)")
    plt.legend()
    plt.tight_layout()

    out = Path(__file__).resolve().parent / "kv_cache_size.png"
    plt.savefig(out, dpi=150)
    plt.close()

    print(f"\nSaved plot: {out}")


def main():
    print_gpu()

    part1_dir = Path(__file__).resolve().parent
    result_path = part1_dir / "kv_cache_measurements.json"

    measured = load_measurements(result_path)

    for name in PROFILE_MODELS:

        # Skip models that were already completely measured.
        if (
            name in measured
            and all(str(n) in measured[name] for n in SEQ_LENS)
        ):
            print(f"\nSkipping completed model: {name}")
            continue

        print(f"\nFree disk space before download:")
        shutil.disk_usage(part1_dir)

        # Each model gets its own temporary download directory.
        with tempfile.TemporaryDirectory(
            prefix="hf_model_",
            dir=part1_dir,
        ) as temporary_cache:

            results = profile_one_model(name, temporary_cache)

            measured[name] = results
            save_measurements(result_path, measured)

            print(f"\nSaved measurements for {name}")
            print(f"Temporary model cache: {temporary_cache}")

        # TemporaryDirectory automatically deletes the downloaded weights.
        gc.collect()
        free()

        usage = shutil.disk_usage(part1_dir)
        print(
            f"Free disk space after cleanup: "
            f"{usage.free / (1024 ** 3):.1f} GiB"
        )

    if all(
        name in measured
        and all(str(n) in measured[name] for n in SEQ_LENS)
        for name in PROFILE_MODELS
    ):
        plot_results(measured)
    else:
        print("\nSome models are not yet completed.")
        print("Run this script again to resume.")


if __name__ == "__main__":
    main()
