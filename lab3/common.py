"""
Shared helpers for the KV cache lab scripts.

Run every script from the lab root, and choose the GPU on the command line, e.g.
    CUDA_VISIBLE_DEVICES=0 python part2/compare_presses.py
"""

import contextlib
import functools
import gc
import random

import torch
from transformers import DynamicCache, pipeline

import kvpress  # registers the "kv-press-text-generation" pipeline

DEVICE = "cuda"
DTYPE = torch.float16  # T4 does not support bfloat16
MODEL = "meta-llama/Llama-3.2-3B-Instruct"
MiB = 2**20


def free():
    gc.collect()
    torch.cuda.empty_cache()


def print_gpu():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GiB")


# Llama 3's chat template writes today's date into every prompt, so results would change from day to day.
# We fix the date to the day the TA reference results were produced.
CHAT_TEMPLATE_DATE = "27 Sep 2026"


def fix_chat_template_date(tokenizer):
    """Make the chat template use CHAT_TEMPLATE_DATE instead of today's date."""
    tokenizer.apply_chat_template = functools.partial(tokenizer.apply_chat_template, date_string=CHAT_TEMPLATE_DATE)


def load_pipeline(model=MODEL):
    """The kvpress text-generation pipeline used in Part 2 (float16, SDPA attention)."""
    pipe = pipeline("kv-press-text-generation", model=model, device=DEVICE, dtype=DTYPE,
                    model_kwargs={"attn_implementation": "sdpa"})
    fix_chat_template_date(pipe.tokenizer)
    return pipe


# ---------------------------------------------------------------- running example: a made-up logbook

QUESTION = "\n\nWhat is the station identifier for Kestrel Island? Reply with the identifier only."
ANSWER = "5831-TV"
FACT = f"Note: the station identifier for Kestrel Island is {ANSWER}."


def make_document(fact_position="middle", n_days=60, seed=0):
    """A made-up logbook; the fact is inserted near the beginning, in the middle or near the end."""
    rng = random.Random(seed)
    staff = ["Imani", "Tomas", "Ren", "Beatriz", "Olek", "Sana", "Hugo", "Mirela"]
    actions = ["inspected", "cleaned", "repaired", "repainted", "measured", "photographed", "restocked", "checked"]
    places = ["north pier", "east greenhouse", "radio hut", "weather mast", "boat shed", "cliff trail", "water tank"]
    lines = [
        f"Day {day}: {rng.choice(staff)} {rng.choice(actions)} the {rng.choice(places)} and recorded "
        f"{rng.randint(3, 97)} items in the inventory. The wind was {rng.choice(['calm', 'moderate', 'strong'])}."
        for day in range(1, n_days + 1)
    ]
    index = {"beginning": 1, "middle": n_days // 2, "end": n_days - 2}[fact_position]
    lines.insert(index, FACT)
    return "Kestrel Island station logbook\n\n" + "\n".join(lines)


def ask(pipe, context, press, max_new_tokens=64):
    """Ask QUESTION about `context`, compressing the context's KV cache with `press` (None = full cache)."""
    return pipe(context, question=QUESTION, press=press, max_new_tokens=max_new_tokens)["answer"].strip()


def context_ids_of(pipe, context):
    """The context tokens exactly as the pipeline prefills them (including the chat template)."""
    ids = pipe.preprocess(context, questions=[""], answer_prefix="", max_context_length=10**9)["context_ids"]
    return ids.to(DEVICE)


def prefill(pipe, context, press):
    """Prefill `context` with `press` and return (context length, cache); the question is not processed."""
    ids = context_ids_of(pipe, context)
    cache = DynamicCache()
    with torch.no_grad(), (press(pipe.model) if press is not None else contextlib.nullcontext()):
        pipe.model.model(input_ids=ids, past_key_values=cache)
    return ids.shape[1], cache


def cache_nbytes(cache):
    """Bytes of the key/value tensors kept in the cache."""
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)
