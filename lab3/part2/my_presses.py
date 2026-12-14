"""
Part 2: your own kvpress presses.

Fill in the TODOs below:
  - MyKeyDiffPress.score()                                  (Part 2.3.2 of the lab spec)
  - KeepFirstLastPress.compress()                           (Part 2.3.3 of the lab spec)
  - MySnapKVPress.score()                                   (Part 2.3.4 of the lab spec)
  - MyPyramidKVPress.layer_budget() and .compress()         (Part 2.3.5 of the lab spec)

Check your work, from the lab root:  python -m pytest part2/tests -q

Everything outside the TODO blocks is provided; do not change the class names or signatures,
because the tests and run_ruler.py import them.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from kvpress import BasePress, ScorerPress
from kvpress.utils import compute_n_kept


@dataclass
class MyKeyDiffPress(ScorerPress):
    """
    KeyDiff scorer: keep the tokens whose key direction differs most from the average key direction.

    For every batch element and every KV head separately, with L the sequence length:
        k_bar = (1 / L) * sum_i  k_i / ||k_i||
        s_i   = -cosine(k_i, k_bar)
    A higher score means "keep".
    """

    compression_ratio: float = 0.0

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs,
    ) -> torch.Tensor:
        """
        keys: (batch, num_kv_heads, seq_len, head_dim), float16 in this lab.
        Returns scores of shape (batch, num_kv_heads, seq_len) in float32 (or higher).
        """
        # TODO(student): implement the KeyDiff score.
        #   1. Compute in float32 or higher.
        #   2. Normalize every key vector to unit length (guard against zero vectors, e.g. clamp the norm).
        #   3. Average the normalized keys along the sequence dimension, separately per batch and per head.
        #   4. Return the negative cosine similarity between every key and that average.
        keys = keys.float()
        key_norms = torch.linalg.vector_norm(keys, ord=2, dim=-1, keepdim=True).clamp_min(1e-8)

        normalized_keys = keys / key_norms

        mean_key = normalized_keys.mean(dim=2)
        mean_norm = torch.linalg.vector_norm(mean_key, ord=2, dim=-1, keepdim=True).clamp_min(1e-8)

        scores = -torch.sum(normalized_keys * mean_key.unsqueeze(2), dim=-1) / mean_norm
        return scores

@dataclass
class KeepFirstLastPress(BasePress):
    """
    Keep the first `n_first` and the last `n_last` positions of the context, drop everything in between.

    Example: seq_len = 10, n_first = 2, n_last = 3  ->  keep positions 0 1 7 8 9
    """

    n_first: int = 4
    n_last: int = 252

    def __post_init__(self):
        for name in ("n_first", "n_last"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.n_first == 0 and self.n_last == 0:
            raise ValueError("n_first and n_last cannot both be 0")

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        keys, values: (batch, num_kv_heads, seq_len, head_dim).
        Returns the kept keys and values, each of shape (batch, num_kv_heads, n_kept, head_dim).
        """
        # TODO(student): implement the selection.
        #   - Keep positions [0, n_first) and [seq_len - n_last, seq_len), in their original order.
        #   - If the two ranges overlap (short sequence), keep each position only once.
        #   - Use the same positions for keys and values.
        #   - The returned tensors must own compact storage: they must not be views into the original,
        #     full-length tensors (see Section 2.4). Check with t.untyped_storage().nbytes() == t.nbytes.
        seq_len = keys.shape[2]

        positions = torch.arange(seq_len, device=keys.device)

        keep_mask = ((positions < self.n_first) | (positions >= seq_len - self.n_last))
        keep_indices = torch.nonzero(keep_mask, as_tuple=True)[0]

        kept_keys = keys.index_select(2, keep_indices)
        kept_values = values.index_select(2, keep_indices)

        return kept_keys, kept_values

@dataclass
class MySnapKVPress(ScorerPress):
    """
    SnapKV scorer: keep the tokens that the last `window_size` tokens (the window) attend to the most.

    For every batch element and every KV head separately, with L the sequence length and w the window size:
      1. Recompute the queries of the window (the press only receives keys and values).
      2. Attention of the window queries over all L keys, causal inside the window, softmax over the L keys.
      3. Average over the w window queries, smooth along the sequence with an average pooling of `kernel_size`,
         and average over the query heads that share the KV head (GQA).
      4. The window itself is always kept.
    A higher score means "keep".
    """

    compression_ratio: float = 0.0
    window_size: int = 64
    kernel_size: int = 5

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs,
    ) -> torch.Tensor:
        """
        hidden_states: (batch, seq_len, hidden_size), the input of this attention layer.
        keys: (batch, num_kv_heads, seq_len, head_dim), RoPE already applied.
        kwargs["position_embeddings"]: (cos, sin), each (batch, seq_len, head_dim).
        module: the attention layer: module.q_proj, module.head_dim, module.config.num_attention_heads,
                module.config.num_key_value_heads.
        Returns scores of shape (batch, num_kv_heads, seq_len) in float32 (or higher).
        """
        w = self.window_size
        bsz, num_kv_heads, seq_len, head_dim = keys.shape
        num_heads = module.config.num_attention_heads
        assert seq_len > w, f"the sequence ({seq_len} tokens) must be longer than the window ({w})"
        # TODO(student): implement the SnapKV score.
        #   1. Queries of the window: module.q_proj on the last w hidden states, reshaped to
        #      (batch, num_heads, w, head_dim), then RoPE with the last w rows of cos and sin
        #      (apply_rotary_pos_emb is imported above; pass the queries twice and keep the first output).
        #   2. Expand the keys to num_heads heads (repeat_kv), logits = q @ k^T / sqrt(head_dim),
        #      mask the keys a window query must not see (the ones after it), softmax over the keys in float32.
        #   3. Keep the columns of the first L - w keys, average over the w queries,
        #      F.avg_pool1d(..., kernel_size, padding=kernel_size // 2, stride=1).
        #   4. Average the num_heads // num_kv_heads query heads of each KV head -> (batch, num_kv_heads, L - w).
        #   5. Append w scores for the window that are larger than every other score.
        query_states = module.q_proj(hidden_states[:, -w:])
        query_states = query_states.view(bsz, w, num_heads, head_dim).transpose(1, 2)

        cos, sin = kwargs["position_embeddings"]
        cos = cos[:, -w:]
        sin = sin[:, -w:]

        query_states, _ = apply_rotary_pos_emb(query_states, query_states, cos, sin)

        query_states = query_states.float()
        key_states = keys.float()

        num_key_value_groups = num_heads // num_kv_heads
        key_states = repeat_kv(key_states, num_key_value_groups,)
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3),) / math.sqrt(head_dim)

        query_positions = torch.arange(seq_len - w, seq_len, device=keys.device)
        key_positions = torch.arange(seq_len, device=keys.device)
        causal_mask = (key_positions.unsqueeze(0) > query_positions.unsqueeze(1))

        attn_weights = attn_weights.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"),)

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32,)

        attn_weights = attn_weights[..., :-w]

        scores = attn_weights.mean(dim=-2)
        scores = F.avg_pool1d(scores, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1,)
        scores = scores.reshape(bsz, num_kv_heads, num_key_value_groups, seq_len - w,)
        scores = scores.mean(dim=2)

        window_score = scores.max().item() + 1.0
        scores = F.pad(scores, (0, w), value=window_score,)

        return scores

@dataclass
class MyPyramidKVPress(MySnapKVPress):
    """
    PyramidKV: SnapKV's scores, but the first layers keep more tokens than the last ones.

    With N layers and n = compute_n_kept(seq_len, compression_ratio), the tokens SnapKV keeps in every layer:
        n_min = window_size + (n - window_size) // beta   tokens in the last layer (n if n <= window_size)
        n_max = 2 * n - n_min                             tokens in the first layer
    and the layers in between decrease linearly, so that the N layers keep N * n tokens in total, as SnapKV.
    """

    compression_ratio: float = 0.5
    beta: int = 20

    def __post_init__(self):
        super().__post_init__()
        if not (self.compression_ratio == 0 or 0.5 <= self.compression_ratio < 1):
            raise ValueError(f"compression_ratio must be 0 or in [0.5, 1), got {self.compression_ratio}")
        if isinstance(self.beta, bool) or not isinstance(self.beta, int) or self.beta < 1:
            raise ValueError(f"beta must be an integer >= 1, got {self.beta!r}")

    def layer_budget(self, layer_idx: int, num_layers: int, seq_len: int) -> int:
        """Number of tokens layer `layer_idx` (0 .. num_layers - 1) keeps out of `seq_len`."""
        # TODO(student): implement the per-layer budget.
        #   - Layer 0 keeps n_max, layer num_layers - 1 keeps n_min, the others lie on the straight line between
        #     them (within one token), and never increase from one layer to the next.
        #   - The num_layers budgets must add up to exactly num_layers * n: round to the nearest integer with
        #     Python's round(); int() truncates and loses tokens.
        #   - With a single layer, keep n.
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        if not 0 <= layer_idx < num_layers:
            raise ValueError(f"layer_idx must be in [0, {num_layers - 1}], got {layer_idx}")

        n = compute_n_kept(seq_len, self.compression_ratio)

        if n <= self.window_size:
            n_min = n
        else:
            n_min = self.window_size + ((n - self.window_size) // self.beta)

        n_max = 2 * n - n_min

        if num_layers == 1:
            return n

        step = (n_max - n_min) / (num_layers - 1)
        budget = round(n_max - layer_idx * step)

        return budget

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        keys, values: (batch, num_kv_heads, seq_len, head_dim).
        module.layer_idx is this layer's index, module.config.num_hidden_layers the number of layers.
        Returns the kept keys and values, each of shape (batch, num_kv_heads, layer_budget(...), head_dim).
        """
        if self.compression_ratio == 0:
            return keys, values
        # TODO(student): implement the selection.
        #   - Get the scores with self.score(...) (inherited from MySnapKVPress).
        #   - Keep, in every head, the layer_budget(...) positions with the highest scores.
        #   - Use the same positions for keys and values, and return tensors with compact storage.
        if self.compression_ratio == 0:
            return keys, values

        seq_len = keys.shape[2]

        n_keep = self.layer_budget(module.layer_idx, module.config.num_hidden_layers, seq_len,)

        scores = self.score(module, hidden_states, keys, values, attentions, kwargs,)

        indices = torch.topk(scores, k=n_keep, dim=-1,).indices
        indices = indices.sort(dim=-1).values

        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, -1, keys.shape[-1])

        kept_keys = torch.gather(keys, dim=2, index=indices_expanded,).contiguous()
        kept_values = torch.gather(values, dim=2, index=indices_expanded,).contiguous()

        return kept_keys, kept_values
