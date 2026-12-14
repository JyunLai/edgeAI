"""
Part 1.1: time to generate 64 tokens with and without the KV cache, for several prompt lengths.

    CUDA_VISIBLE_DEVICES=0 python part1/time_generation.py
    CUDA_VISIBLE_DEVICES=0 python part1/time_generation.py --lengths 256 1024 2048 4096 8192

Prints a table and saves the plot to part1/generation_time.png.
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DEVICE, DTYPE, print_gpu

MODEL = "meta-llama/Llama-3.2-1B-Instruct"
N_NEW = 64


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 2048, 4096],
                        help="prompt lengths in tokens (8192 is the slowest, especially without the cache)")
    parser.add_argument("--new_tokens", type=int, default=N_NEW, help="tokens to generate in every measurement")
    args = parser.parse_args()

    print_gpu()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE, device_map=DEVICE).eval()

    def time_generate(prompt_len, use_cache):
        ids = torch.randint(0, 1000, (1, prompt_len), device=DEVICE)  # token content does not matter for timing
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.new_tokens,
                           min_new_tokens=args.new_tokens, do_sample=False, use_cache=use_cache,
                           pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        return time.time() - t0

    time_generate(args.lengths[0], True), time_generate(args.lengths[0], False)  # warm-up
    t_cache, t_nocache = [], []
    for n in args.lengths:  # one row per prompt length, printed as soon as it is measured
        t_cache.append(time_generate(n, True))
        t_nocache.append(time_generate(n, False))
        a, b = t_cache[-1], t_nocache[-1]
        print(f"prompt {n:5d} | use_cache=True {a:6.2f}s | use_cache=False {b:6.2f}s | {b / a:4.1f}x", flush=True)

    plt.figure(figsize=(5, 3.5))
    plt.plot(args.lengths, t_cache, "o-", label="use_cache=True")
    plt.plot(args.lengths, t_nocache, "o-", label="use_cache=False")
    plt.xlabel("prompt length (tokens)")
    plt.ylabel("time (s)")
    plt.legend()
    plt.title(f"Time to generate {args.new_tokens} tokens")
    out = Path(__file__).resolve().parent / "generation_time.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
