import os
import math
import time
import torch
import triton
import triton.language as tl
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

# ---------------------------------------------------------------- config (env only for local experiments)
DK = 2.0        # key quant step (weighted PCA space)
DV = 2.0        # value quant step
KEEP = 0.18    # fraction of context KV entries kept (global ranking)
CHUNK = 2048   # KVzip reconstruction chunk
VW = 0.0         # >0: weight KVzip score by (value contribution through o_proj)^VW
STEPS = [(3.0, 1.0), (4.0, 1.0), (4.0, 1.0), (8.0, 1.0), (4.0, 1.0), (4.0, 1.0), (4.0, 1.5), (2.5, 1.5), (8.0, 2.5), (8.0, 2.0), (8.0, 4.0), (4.0, 2.0), (4.0, 2.0), (2.5, 1.600000023841858), (4.0, 4.0), (4.0, 2.200000047683716), (1.0, 4.0), (8.0, 3.0), (1.5, 4.0), (2.0, 4.0), (4.0, 4.0), (2.0, 4.5), (4.0, 5.5), (2.5, 6.0), (2.5, 8.0), (2.5, 8.0), (2.0, 8.0), (4.0, 8.0), (5.0, 12.0), (4.0, 22.0), (6.0, 22.0), (4.0, 28.0), (5.0, 34.0), (4.0, 50.0), (2.5, 42.0), (8.0, 26.0)]   # per-layer (key step, value step)
LO = 0.0         # extra fraction kept at coarse precision (next-ranked after KEEP)
LOMUL = 3.0   # step multiplier for the coarse tier
DZ = 0.5       # dead-zone rounding: q = sign(u) floor(|u| + 1 - DZ); 0.5 = plain rounding
RO = 0.0       # reconstruction offset toward zero (in steps) for nonzero bins
SMOOTH = 0   # >0: score = max over +-SMOOTH neighbours (keep contiguous spans)
ADAPT_TAU = 0.008     # >0: per-sample total keep = min(KEEP+LO, max(frac(score>=tau), FLOOR))
ADAPT_FLOOR = 0.03  #     -> only easy/repetitive contexts keep less than KEEP
HFLOOR = 0.0  # >0: every (layer, head) keeps at least its own top HFLOOR fraction
LEV = 0.0       # >0: score *= (key leverage / mean)^LEV per head (Compactor-style)
STEPS2_FILE = ""    # optional per-component [L,2,8,128] step table (.pt); overrides
MMSE = 0         # >0: Laplace conditional-mean dequantization shift (0 extra bytes)
RMASK = 1
PRED = 1       # >0: lossless rANS coding for single-tier keep mask
TAIL = 0         # >0: always keep last TAIL context tokens before question
QB = 512                                           # query block for score computation
LAYER_GROUP = 2
N_FIX = 3                                          # "<|im_start|>user\n" prefix: recomputed in __init__
N_SINK = 4                                         # positions < N_SINK always kept
KVZIP_BUDGET = 30.0   # s from compress() start; KVzip aborted beyond -> keep-all
TEST_FAIL = ""    # local guard test only: "oom" | "time"


class _KVzipAbort(Exception):
    pass

# ---------------------------------------------------------------- static rANS, variable-length rows (GPU, Triton)
PROB_BITS = 15
PROB_SCALE = 1 << PROB_BITS
KMAX = 255


@triton.jit
def _enc_var(sym_ptr, nrow_ptr, start_ptr, freq_ptr, out_ptr, len_ptr, S, N, A, CAP,
             PROB_BITS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    m = rows < S
    rows64 = rows.to(tl.int64)
    nr = tl.load(nrow_ptr + rows, mask=m, other=0).to(tl.int64)
    x = tl.full([BLOCK], 1 << 23, tl.int64)
    ptr = tl.zeros([BLOCK], tl.int64)
    xmax_base = ((1 << 23) >> PROB_BITS) << 8
    for j in range(0, N):
        i = nr - 1 - j
        act = m & (i >= 0)
        s = tl.load(sym_ptr + rows64 * N + i, mask=act, other=0).to(tl.int64)
        st = tl.load(start_ptr + rows64 * A + s, mask=act, other=0).to(tl.int64)
        fr = tl.load(freq_ptr + rows64 * A + s, mask=act, other=1).to(tl.int64)
        xmax = xmax_base * fr
        for _ in tl.static_range(3):
            emit = (x >= xmax) & act
            tl.store(out_ptr + rows64 * CAP + ptr, (x & 255).to(tl.uint8), mask=emit)
            ptr = tl.where(emit, ptr + 1, ptr)
            x = tl.where(emit, x >> 8, x)
        x = tl.where(act, (x // fr) * (1 << PROB_BITS) + (x % fr) + st, x)
    for b in tl.static_range(4):
        tl.store(out_ptr + rows64 * CAP + ptr, ((x >> (8 * b)) & 255).to(tl.uint8), mask=m)
        ptr = ptr + 1
    tl.store(len_ptr + rows, ptr.to(tl.int32), mask=m)


@triton.jit
def _dec_var(buf_ptr, off_ptr, len_ptr, nrow_ptr, cum_ptr, sym_out_ptr, S, N, A,
             PROB_BITS: tl.constexpr, LOG_A: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    m = rows < S
    rows64 = rows.to(tl.int64)
    nr = tl.load(nrow_ptr + rows, mask=m, other=0).to(tl.int64)
    base = tl.load(off_ptr + rows, mask=m, other=0).to(tl.int64)
    ln = tl.load(len_ptr + rows, mask=m, other=0).to(tl.int64)
    rd = m & (ln >= 4)
    p = base + ln
    x = tl.zeros([BLOCK], tl.int64)
    for b in tl.static_range(4):
        p = tl.where(rd, p - 1, p)
        x = (x << 8) | tl.load(buf_ptr + p, mask=rd, other=0).to(tl.int64)
    mask_p = (1 << PROB_BITS) - 1
    for i in range(0, N):
        act = rd & (i < nr)
        slot = x & mask_p
        lo = tl.zeros([BLOCK], tl.int64)
        hi = tl.full([BLOCK], 0, tl.int64) + A
        for _ in tl.static_range(LOG_A):
            mid = (lo + hi) // 2
            cm = tl.load(cum_ptr + rows64 * (A + 1) + mid, mask=act, other=0).to(tl.int64)
            go = cm <= slot
            lo = tl.where(go, mid, lo)
            hi = tl.where(go, hi, mid)
        s = lo
        st = tl.load(cum_ptr + rows64 * (A + 1) + s, mask=act, other=0).to(tl.int64)
        fr = tl.load(cum_ptr + rows64 * (A + 1) + s + 1, mask=act, other=1).to(tl.int64) - st
        tl.store(sym_out_ptr + rows64 * N + i, s.to(tl.int16), mask=act)
        x = tl.where(act, fr * (x >> PROB_BITS) + slot - st, x)
        for _ in tl.static_range(3):
            need = (x < (1 << 23)) & act & (p > base)
            p = tl.where(need, p - 1, p)
            byte = tl.load(buf_ptr + p, mask=need, other=0).to(tl.int64)
            x = tl.where(need, (x << 8) | byte, x)


def _deq_scale(bq):
    return torch.exp2(bq.float() / 16.0 - 8.0)


def _deq_p0(z):
    return torch.sigmoid((z.float() - 128.0) / 16.0)


def build_tables(center, scale, K, z=None):
    """z (uint8, optional): explicit probability of the centre symbol, p0 = sigmoid((z-128)/16); the remaining mass
    follows the discretised Laplace shape over the non-centre symbols."""
    S = center.shape[0]
    A = 2 * KMAX + 2
    dev = center.device
    b = scale.float().clamp_min(0.02)[:, None]
    a = torch.arange(A - 1, device=dev)[None, :] - K[:, None]
    valid = a.abs() <= K[:, None]
    t = a.float()
    cdf = lambda u: torch.where(u < 0, 0.5 * torch.exp(u / b), 1 - 0.5 * torch.exp(-u / b))
    p = (cdf(t + 0.5) - cdf(t - 0.5)).clamp_min(0) * valid
    if z is not None:
        p0 = _deq_p0(z)[:, None]
        tail = p * (a != 0)
        tail = tail / tail.sum(1, keepdim=True).clamp_min(1e-30)
        p = torch.where(a == 0, p0.expand_as(p), tail * (1 - p0)) * valid
    n_sym = valid.sum(1, keepdim=True) + 1
    budget = PROB_SCALE - n_sym
    pn = p / p.sum(1, keepdim=True).clamp_min(1e-30)
    f = torch.floor(pn * budget.float()).to(torch.int64) * valid + valid.to(torch.int64)
    esc = torch.ones(S, 1, dtype=torch.int64, device=dev)
    rem = PROB_SCALE - f.sum(1) - 1
    f[torch.arange(S, device=dev), K.long()] += rem
    freq = torch.cat([f, esc], 1)
    cum = torch.cat([torch.zeros(S, 1, dtype=torch.int64, device=dev), freq.cumsum(1)], 1)
    return freq.to(torch.int32), cum.to(torch.int32)


def encode(q, n):
    """q int [S, N] (left-aligned, entries beyond n[r] ignored), n int [S]."""
    S, N = q.shape
    q = q.to(torch.int64)
    n = n.to(torch.int64)
    valid = torch.arange(N, device=q.device)[None, :] < n[:, None]
    qf = torch.where(valid, q.float(), torch.full_like(q, 0, dtype=torch.float32) * float("nan"))
    center = torch.nan_to_num(qf.nanmedian(1).values, nan=0.0).round().to(torch.int64)
    d = torch.where(valid, q - center[:, None], torch.zeros_like(q))
    K = d.abs().amax(1).clamp(max=KMAX).to(torch.int32)
    raw = (d.abs().float().sum(1) / n.clamp_min(1).float()).clamp_min(0.02)
    bq0 = torch.round((torch.log2(raw) + 8.0) * 16.0).clamp(0, 255).to(torch.int64)  # moment estimate (log-scale)
    # Encoder-only refinement: pick, per stream, the scale byte whose *integer* rANS table gives the shortest code
    # for this stream's histogram (the moment estimate badly mis-fits near-constant streams). The decoder rebuilds the
    # table from the stored byte exactly as before -> same format, bit-identical reconstruction.
    A0 = 2 * KMAX + 1
    hist = torch.zeros(S, A0 + 1, device=q.device).scatter_add_(
        1, torch.where(valid, (d.clamp(-KMAX, KMAX) + KMAX), torch.full_like(d, A0)), valid.float())[:, :A0]
    c32 = center.to(torch.int32)
    # ML estimate of the centre probability is the empirical zero frequency (independent of the tail shape)
    p0e = (hist[:, KMAX] / n.clamp_min(1).float()).clamp(1e-4, 1 - 1e-4)
    zq = torch.round(16.0 * torch.log(p0e / (1 - p0e)) + 128.0).clamp(0, 255).to(torch.int64)
    best_bits = None
    for off in range(-64, 17, 4):
        bq_c = (bq0 + off).clamp(0, 255)
        f_c, _ = build_tables(c32, _deq_scale(bq_c), K, zq)
        # cost = sum_a hist[a] * (PROB_BITS - log2 freq[a]); table column a <-> symbol d = a - K (row-dependent shift)
        idx = (torch.arange(A0, device=q.device)[None, :] - KMAX + K[:, None].long()).clamp(0, f_c.shape[1] - 2)
        fa = f_c.gather(1, idx).float().clamp_min(1)
        bits = (hist * (PROB_BITS - torch.log2(fa))).sum(1)
        if best_bits is None:
            best_bits, bq = bits, bq_c
        else:
            better = bits < best_bits
            best_bits = torch.where(better, bits, best_bits)
            bq = torch.where(better, bq_c, bq)
    bq = bq.to(torch.uint8)
    scale = _deq_scale(bq)
    freq, cum = build_tables(c32, scale, K, zq)
    A = freq.shape[1]
    esc_mask = (d.abs() > K[:, None]) & valid
    sym = torch.where(esc_mask, torch.full_like(d, A - 1), d + K[:, None]).to(torch.int32)
    sym = torch.where(valid, sym, torch.zeros_like(sym))
    escapes = q[esc_mask]
    CAP = N * 2 + 8
    out = torch.empty(S, CAP, dtype=torch.uint8, device=q.device)
    lens = torch.empty(S, dtype=torch.int32, device=q.device)
    BLOCK = 64
    _enc_var[(triton.cdiv(S, BLOCK),)](sym.contiguous(), n.to(torch.int32).contiguous(), cum[:, :-1].contiguous(),
                                       freq.contiguous(), out, lens, S, N, A, CAP, PROB_BITS=PROB_BITS, BLOCK=BLOCK)
    lens = torch.where(K == 0, torch.zeros_like(lens), lens)          # constant stream: nothing to store
    keep = torch.arange(CAP, device=q.device)[None, :] < lens[:, None]
    center = center.to(torch.int32)
    cm = int(center.abs().max()) if center.numel() else 0
    c = center.to(torch.int8) if cm < 127 else (center.to(torch.int16) if cm < 32767 else center)
    ln = lens.to(torch.int16) if int(lens.max()) < 32767 else lens          # int16 (no uint16 in torch.save-safe ops)
    return {"c": c, "b": bq, "K": K.to(torch.uint8), "len": ln, "data": out[keep], "esc": escapes.to(torch.int32),
            "z": zq[K > 0].to(torch.uint8)}                                    # p0 byte only for non-constant streams


def decode(e, n, N, mmse=False):
    center = e["c"].to(torch.int32)
    K = e["K"].to(torch.int32)
    S = center.shape[0]
    z = torch.zeros(S, dtype=torch.int64, device=center.device)
    z[K > 0] = e["z"].to(torch.int64)
    freq, cum = build_tables(center, _deq_scale(e["b"]), K, z)
    A = freq.shape[1]
    lens = e["len"].to(torch.int32)
    offs = torch.zeros_like(lens, dtype=torch.int64)
    offs[1:] = lens.to(torch.int64).cumsum(0)[:-1]
    sym = torch.zeros(S, N, dtype=torch.int16, device=center.device)
    BLOCK = 64
    LOG_A = int(A - 1).bit_length()
    _dec_var[(triton.cdiv(S, BLOCK),)](e["data"], offs, lens, n.to(torch.int32).contiguous(), cum.contiguous(), sym,
                                       S, N, A, PROB_BITS=PROB_BITS, LOG_A=LOG_A, BLOCK=BLOCK)
    sym = sym.to(torch.int32)
    q = sym - K[:, None] + center[:, None]
    valid = torch.arange(N, device=q.device)[None, :] < n.to(q.device)[:, None]
    esc_mask = (sym == (A - 1)) & valid
    if esc_mask.any():
        q[esc_mask] = e["esc"].to(torch.int32)
    if mmse:
        b = _deq_scale(e["b"]).clamp(0.025, 64.0)[:, None]
        delta = ((1.0 - DZ) + 1.0 / torch.expm1(1.0 / b) - b).clamp(0.0, 0.49)
        qf = q.float()
        qf = torch.where((qf != 0) & (~esc_mask), qf - torch.sign(qf) * delta, qf)
        return torch.where(valid, qf, torch.zeros_like(qf))
    return torch.where(valid, q, torch.zeros_like(q))




def encode_mask(bits_bool):
    S, M = bits_bool.shape
    dev = bits_bool.device
    p0 = (~bits_bool).float().mean(1).clamp(1e-4, 1.0 - 1e-4)
    zq = torch.round(16.0 * torch.log(p0 / (1.0 - p0)) + 128.0).clamp(0, 255).to(torch.uint8)
    f0 = torch.round(_deq_p0(zq) * (PROB_SCALE - 2)).to(torch.int64) + 1
    freq = torch.stack([f0, PROB_SCALE - f0], 1).to(torch.int32)
    cum = torch.stack([torch.zeros_like(f0), f0, torch.full_like(f0, PROB_SCALE)], 1).to(torch.int32)
    n = torch.full((S,), M, dtype=torch.int32, device=dev)
    CAP = M + 16
    out = torch.empty(S, CAP, dtype=torch.uint8, device=dev)
    lens = torch.empty(S, dtype=torch.int32, device=dev)
    _enc_var[(triton.cdiv(S, 64),)](bits_bool.to(torch.int32).contiguous(), n, cum[:, :-1].contiguous(), freq.contiguous(), out, lens, S, M, 2, CAP, PROB_BITS=PROB_BITS, BLOCK=64)
    keep = torch.arange(CAP, device=dev)[None, :] < lens[:, None]
    return {"z": zq, "len": lens.to(torch.int16) if int(lens.max()) < 32767 else lens, "data": out[keep]}

def decode_mask(e, S, M):
    zq = e["z"]
    dev = zq.device
    f0 = torch.round(_deq_p0(zq) * (PROB_SCALE - 2)).to(torch.int64) + 1
    cum = torch.stack([torch.zeros_like(f0), f0, torch.full_like(f0, PROB_SCALE)], 1).to(torch.int32)
    lens = e["len"].to(torch.int32)
    offs = torch.zeros_like(lens, dtype=torch.int64)
    offs[1:] = lens.to(torch.int64).cumsum(0)[:-1]
    n = torch.full((S,), M, dtype=torch.int32, device=dev)
    sym = torch.zeros(S, M, dtype=torch.int16, device=dev)
    _dec_var[(triton.cdiv(S, 64),)](e["data"], offs, lens, n, cum.contiguous(), sym, S, M, 2, PROB_BITS=PROB_BITS, LOG_A=1, BLOCK=64)
    return sym > 0

def _packbits(b):  # bool [..., M] -> uint8 [..., ceil(M/8)]
    M = b.shape[-1]
    pad = (-M) % 8
    if pad:
        b = torch.nn.functional.pad(b, (0, pad))
    b = b.view(*b.shape[:-1], -1, 8).to(torch.uint8)
    w = (1 << torch.arange(8, device=b.device, dtype=torch.uint8))
    return (b * w).sum(-1).to(torch.uint8)


def _unpackbits(p, M):
    w = (1 << torch.arange(8, device=p.device, dtype=torch.uint8))
    b = (p[..., None] & w) > 0
    return b.view(*p.shape[:-1], -1)[..., :M]


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        self.model = model
        cfg = model.config
        theta = float(getattr(cfg, "rope_theta", 1e6))
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, 128, 2, dtype=torch.float32, device="cuda") / 128))
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        a = torch.load(path, map_location="cuda")
        self.T = {k: a[k]["T"].float() for k in ("k", "v")}
        self.Ti = {k: torch.linalg.inv(self.T[k]) for k in ("k", "v")}
        _dq = lambda x: (x[0].float() * x[1].float()) if isinstance(x, (tuple, list)) else x.float()
        self.lv_in, self.lv_out = _dq(a["lv_in"]), _dq(a["lv_out"])
        self.vk_in, self.vk_out = _dq(a["vk_in"]), _dq(a["vk_out"])
        self.joint_kv = bool(a.get("joint_kv", False))
        self.mu = {k: a[k]["mu"].float() for k in ("k", "v")}
        L = cfg.num_hidden_layers
        self.steps = list(STEPS) if STEPS else [(DK, DV)] * L
        assert len(self.steps) == L
        self.st2 = None
        if STEPS2_FILE:
            st2 = torch.load(STEPS2_FILE, map_location="cpu").float()
            assert st2.shape == (L, 2, 8, 128), st2.shape
            self.st2 = st2.cuda()
        pre = tokenizer("<|im_start|>user\n", add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        assert pre.shape[1] == N_FIX
        with torch.no_grad():
            out = model(input_ids=pre, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
        self.prefix = [(l.keys.clone(), l.values.clone()) for l in out.past_key_values.layers]
        self.prefix_ids = pre[0].tolist()
        del out
        # KVzip reconstruction prompts (kvpress wording)
        text = tokenizer.apply_chat_template([{"role": "user", "content": "@@@@"}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        suffix_text = text.split("@@@@")[1]
        enc = lambda s: tokenizer(s, add_special_tokens=False).input_ids
        self.suffix_ids = enc(suffix_text)
        self.rep_first = enc("\n\nRepeat the previous context exactly.")
        self.rep_next = enc("\n\nRepeat the part of the previous context exactly, starting with")
        # Compile + self-test the rANS kernels here (__init__ is outside the per-sample time limit). Covers Triton's
        # integer specialisations of N / CAP=2N+8 (==1, %16==0, other) so no sample pays a JIT compile.
        for n_ in (1, 16, 17, 20):
            q_ = torch.randint(-3, 4, (16, n_), device="cuda", dtype=torch.int32)
            q_[0] = 0                                                     # one constant row (K == 0 path)
            nn_ = torch.full((16,), n_, device="cuda", dtype=torch.int32)
            assert torch.equal(decode(encode(q_, nn_), nn_, n_), q_), "rANS self-test failed"
        for m_ in (16, 33):
            mb = torch.rand(16, m_, device="cuda") < 0.22
            assert torch.equal(decode_mask(encode_mask(mb), 16, m_), mb), "mask rANS self-test failed"
        torch.cuda.synchronize()

    def _rope(self, x, pos, inverse=False):  # x [..., N, 128] float, pos broadcastable [..., N]
        f = pos.float()[..., None] * self.inv_freq
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos(), emb.sin()
        if inverse:
            sin = -sin
        return x * cos + torch.cat([-x[..., 64:], x[..., :64]], -1) * sin

    # ------------------------------------------------------------ KVzip scoring (query-agnostic)
    @torch.no_grad()
    def _kvzip_scores(self, kv, ids, deadline=float("inf")):
        T = kv[0][0].shape[2]
        L = len(kv)
        ids = ids[0].tolist()
        score = torch.zeros(L, 8, T, device="cuda")
        cache = DynamicCache()
        for li, (k, v) in enumerate(kv):
            cache.update(k, v, li)
        state = {}
        hooks = []
        for li, layer in enumerate(self.model.model.layers):
            def hk(mod, args, kw, li=li):
                hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
                cos, sin = kw["position_embeddings"]
                shp = (*hs.shape[:-1], -1, 128)
                q = mod.q_norm(mod.q_proj(hs).view(shp)).transpose(1, 2)
                kn = mod.k_norm(mod.k_proj(hs).view(shp)).transpose(1, 2)
                q, kn = apply_rotary_pos_emb(q, kn, cos, sin)
                s, e = state["s"], state["e"]
                kc = kv[li][0][0]
                ksub = torch.cat([kc[:, :N_SINK], kc[:, s:e], kn[0]], 1).float()      # [8, 4+c+n, 128]
                n = q.shape[2]
                c = e - s
                qg = q[0].reshape(8, 4, n, 128)
                best = torch.zeros(8, c, device="cuda")
                for q0 in range(0, n, QB):
                    q1 = min(n, q0 + QB)
                    lg = torch.einsum("hgqd,htd->hgqt", qg[:, :, q0:q1].float(), ksub) / math.sqrt(128)
                    # causal mask on the new-token block
                    qi = torch.arange(q0, q1, device="cuda")[:, None]
                    kj = torch.arange(n, device="cuda")[None, :]
                    lg[..., N_SINK + c:] = lg[..., N_SINK + c:].masked_fill(kj > qi, float("-inf"))
                    a = lg.softmax(-1)[..., N_SINK:N_SINK + c]                                # [8,4,qb,c]
                    best = torch.maximum(best, a.amax(dim=(1, 2)))
                    del lg, a
                score[li, :, s:e] = torch.maximum(score[li, :, s:e], best)
            hooks.append(layer.self_attn.register_forward_pre_hook(hk, with_kwargs=True))
        try:
            for s in range(N_FIX, T, CHUNK):
                e = min(T, s + CHUNK)
                prompt = self.rep_first if s == N_FIX else self.rep_next + ids[s - 8:s]
                new = prompt + self.suffix_ids + ids[s:e]
                state["s"], state["e"] = s, e
                n = len(new)
                pos = torch.arange(T, T + n, device="cuda")
                self.model(input_ids=torch.tensor([new], device="cuda"), position_ids=pos[None],
                           cache_position=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache.crop(T)
                torch.cuda.synchronize()
                if TEST_FAIL == "oom":
                    raise torch.OutOfMemoryError("forced (local guard test)")
                if TEST_FAIL == "time" or time.time() > deadline:
                    raise _KVzipAbort()
        finally:
            for h in hooks:
                h.remove()
        del cache
        return score

    def _guarded_scores(self, kv, ids, t_start):
        """KVzip scores, or None (-> keep-all for this sample) on OOM / time budget exceeded. Never raises those."""
        try:
            score = self._kvzip_scores(kv, ids, deadline=t_start + KVZIP_BUDGET)
        except (torch.OutOfMemoryError, _KVzipAbort):
            score = None
        torch.cuda.empty_cache()   # release replay workspace (keeps the allocator's reserved pool small on a 32 GB card)
        return score

    def _to_z(self, kind, li, X):
        return torch.einsum("hde,hne->hnd", self.T[kind][li], X - self.mu[kind][li][:, None])

    def _from_z(self, kind, li, z):
        return torch.einsum("hde,hne->hnd", self.Ti[kind][li], z) + self.mu[kind][li][:, None]

    # ------------------------------------------------------------ compress / decompress
    @torch.no_grad()
    def compress(self, kv, queries, info):
        t_start = time.time()
        T = kv[0][0].shape[2]
        L = len(kv)
        assert info["input_ids"][0, :N_FIX].tolist() == self.prefix_ids, "unexpected chat prefix"
        ids = info["input_ids"][:, :T]
        M = T - N_FIX
        if KEEP < 1.0:
            score = self._guarded_scores(kv, ids, t_start)
        if KEEP < 1.0 and score is not None:
            sc = score[:, :, N_FIX:].clone()
            if VW > 0:   # value contribution ||M^1/2 v|| (T_v = PCA basis @ M^1/2), normalised per layer
                for li in range(L):
                    vn = torch.einsum("hde,hne->hnd", self.T["v"][li], kv[li][1][0, :, N_FIX:].float()).norm(dim=-1)
                    sc[li] *= (vn / vn.mean()).pow(VW)
            if LEV > 0:   # statistical leverage of each (post-RoPE) key within its head: k^T (K^T K)^-1 k
                for li in range(L):
                    Kh = kv[li][0][0, :, N_FIX:].float()                                   # [8,M,128]
                    G = Kh.transpose(1, 2) @ Kh + 1e-3 * torch.eye(128, device="cuda")      # [8,128,128]
                    lev = (Kh @ torch.linalg.inv(G) * Kh).sum(-1).clamp_min(1e-9)          # [8,M]
                    sc[li] *= (lev / lev.mean(-1, keepdim=True)).pow(LEV)
            if SMOOTH > 0:
                sc = torch.nn.functional.max_pool1d(sc.view(-1, 1, M), 2 * SMOOTH + 1, 1, SMOOTH).view(L, 8, M)
            sc[:, :, :max(0, N_SINK - N_FIX)] = float("inf")
            if TAIL > 0:
                sc[:, :, -min(TAIL, M):] = float("inf")
            keep_frac, lo_frac = KEEP, LO
            if ADAPT_TAU > 0:   # total budget capped at KEEP+LO; only easy/repetitive contexts go below; tiers scale together
                tot = min(KEEP + LO, max(float((sc >= ADAPT_TAU).float().mean()), ADAPT_FLOOR))
                keep_frac, lo_frac = tot * KEEP / (KEEP + LO), tot * LO / (KEEP + LO)
            flat = sc.flatten()
            k_hi = max(1, int(round(keep_frac * flat.numel())))
            hi = sc >= flat.kthvalue(flat.numel() - k_hi + 1).values               # [L,8,M]
            if HFLOOR > 0:   # DuoAttention-style: global top-k starves ~1/3 of heads (<2% kept); give each a minimum
                hi.scatter_(-1, sc.topk(max(1, int(round(HFLOOR * M))), dim=-1).indices, True)
            k_all = min(flat.numel(), int(round((keep_frac + lo_frac) * flat.numel())))
            lo = (sc >= flat.kthvalue(flat.numel() - k_all + 1).values) & ~hi if LO > 0 else None
            del sc, flat
        else:
            hi = torch.ones(L, 8, M, dtype=torch.bool, device="cuda")
            lo = None
        out = {"T": T, "groups": self._enc_tier(kv, hi, 1.0)}
        if lo is not None:
            # joint tier map {0: dropped, +1: fine, -1: coarse}, rANS-coded per (layer, head) row (~1.06 vs 2 bits/pos)
            tmap = hi.to(torch.int32) - lo.to(torch.int32)
            out["tmap"] = encode(tmap.view(L * 8, M), torch.full((L * 8,), M, dtype=torch.int32, device="cuda"))
            out["groups_lo"] = self._enc_tier(kv, lo, LOMUL)
        elif RMASK > 0:
            out["bmap"] = encode_mask(hi.view(L * 8, M))
        else:
            out["keep"] = _packbits(hi)
        return out

    def _step(self, li, kind, mul):
        """scalar step, or [8,1,128] per-component steps (broadcast over tokens)."""
        if self.st2 is not None:
            return self.st2[li, kind][:, None, :] * mul
        return self.steps[li][kind] * mul

    def _enc_tier(self, kv, keep, mul):
        L, M = len(kv), keep.shape[-1]
        cnt = keep.sum(-1)
        groups, prev_vg, prev_kg = [], None, None
        for g0 in range(0, L, LAYER_GROUP):
            lis = list(range(g0, min(L, g0 + LAYER_GROUP)))
            Nmax = max(1, int(cnt[lis].max()))
            rows, ns = [], []
            for li in lis:
                k, v = kv[li]
                order = torch.argsort((~keep[li]).to(torch.int8), dim=-1, stable=True)[:, :Nmax]
                pos = order + N_FIX
                gi = pos[:, :, None].expand(8, Nmax, 128)
                K = self._rope(k[0].gather(1, gi).float(), pos, inverse=True)
                V = v[0].gather(1, gi).float()
                zk, zv = self._to_z("k", li, K), self._to_z("v", li, V)
                if PRED > 0 and mul == 1.0:
                    if li > 0:
                        xlv = torch.cat([prev_vg[order].reshape(8, Nmax, 1024), prev_kg[order].reshape(8, Nmax, 1024)], dim=-1) if self.joint_kv else prev_vg[order].reshape(8, Nmax, 1024)
                        vp = torch.einsum("hnr,hro->hno", xlv @ self.lv_in[li - 1], self.lv_out[li - 1])
                    else:
                        vp = 0.0
                    sv = self._step(li, 1, mul)
                    uv = (zv - vp) / sv
                    qv = (torch.sign(uv) * torch.floor(uv.abs() + (1.0 - DZ))).to(torch.int32)
                    vslot = torch.arange(Nmax, device="cuda")[None, :] < cnt[li][:, None]
                    zvh = torch.where(vslot[:, :, None], torch.sign(qv.float()) * (qv.float().abs() - RO).clamp_min(0) * sv + vp, torch.zeros_like(zv))
                    curr_vg = torch.zeros(M, 8, 128, device="cuda")
                    curr_vg.permute(1, 0, 2).scatter_(1, order[:, :, None].expand(8, Nmax, 128), zvh)
                    if self.joint_kv:
                        if li > 0:
                            xvk = torch.cat([curr_vg[order].reshape(8, Nmax, 1024), prev_kg[order].reshape(8, Nmax, 1024)], dim=-1)
                            kp = torch.einsum("hnr,hro->hno", xvk @ self.vk_in[li], self.vk_out[li])
                        else:
                            kp = torch.einsum("hnr,hro->hno", curr_vg[order].reshape(8, Nmax, 1024) @ self.vk_in[0, :1024], self.vk_out[0])
                    else:
                        kp = torch.einsum("hnr,hro->hno", curr_vg[order].reshape(8, Nmax, 1024) @ self.vk_in[li], self.vk_out[li])
                    sk = self._step(li, 0, mul)
                    uk = (zk - kp) / sk
                    qk = (torch.sign(uk) * torch.floor(uk.abs() + (1.0 - DZ))).to(torch.int32)
                    prev_vg = curr_vg
                    if self.joint_kv:
                        zkh = torch.where(vslot[:, :, None], torch.sign(qk.float()) * (qk.float().abs() - RO).clamp_min(0) * sk + kp, torch.zeros_like(zk))
                        curr_kg = torch.zeros(M, 8, 128, device="cuda")
                        curr_kg.permute(1, 0, 2).scatter_(1, order[:, :, None].expand(8, Nmax, 128), zkh)
                        prev_kg = curr_kg
                else:
                    uk, uv = zk / self._step(li, 0, mul), zv / self._step(li, 1, mul)
                    qk = (torch.sign(uk) * torch.floor(uk.abs() + (1.0 - DZ))).to(torch.int32)
                    qv = (torch.sign(uv) * torch.floor(uv.abs() + (1.0 - DZ))).to(torch.int32)
                for q in (qk, qv):
                    rows.append(q.permute(0, 2, 1).reshape(-1, Nmax))
                    ns.append(cnt[li].repeat_interleave(128))
            groups.append(encode(torch.cat(rows, 0), torch.cat(ns, 0)))
        return groups

    def _dec_group(self, e, keep, lis, mul, prev_vg=None):
        """-> list of (K [8,Nmax,128] post-RoPE, V [8,Nmax,128], cnt [8]) for layers lis."""
        cnt = keep.sum(-1)
        Nmax = max(1, int(cnt[lis].max()))
        n = torch.cat([cnt[l].repeat_interleave(128) for l in lis for _ in (0, 1)], 0)
        q = decode(e, n, Nmax, mmse=(MMSE > 0))
        prev_vg, prev_kg = prev_vg if isinstance(prev_vg, tuple) else (prev_vg, None)
        res, r = [], 0
        for l in lis:
            order = torch.argsort((~keep[l]).to(torch.int8), dim=-1, stable=True)[:, :Nmax]
            pos = order + N_FIX
            qk = q[r:r + 1024].view(8, 128, Nmax).permute(0, 2, 1).float(); r += 1024
            qv = q[r:r + 1024].view(8, 128, Nmax).permute(0, 2, 1).float(); r += 1024
            zk = torch.sign(qk) * (qk.abs() - RO).clamp_min(0) * self._step(l, 0, mul)
            zv = torch.sign(qv) * (qv.abs() - RO).clamp_min(0) * self._step(l, 1, mul)
            if PRED > 0 and mul == 1.0:
                if l > 0:
                    xlv = torch.cat([prev_vg[order].reshape(8, Nmax, 1024), prev_kg[order].reshape(8, Nmax, 1024)], dim=-1) if self.joint_kv else prev_vg[order].reshape(8, Nmax, 1024)
                    vp = torch.einsum("hnr,hro->hno", xlv @ self.lv_in[l - 1], self.lv_out[l - 1])
                else:
                    vp = 0.0
                vslot = torch.arange(Nmax, device="cuda")[None, :] < cnt[l][:, None]
                zv = torch.where(vslot[:, :, None], zv + vp, torch.zeros_like(zv))
                curr_vg = torch.zeros(keep.shape[-1], 8, 128, device="cuda")
                curr_vg.permute(1, 0, 2).scatter_(1, order[:, :, None].expand(8, Nmax, 128), zv)
                if self.joint_kv:
                    if l > 0:
                        xvk = torch.cat([curr_vg[order].reshape(8, Nmax, 1024), prev_kg[order].reshape(8, Nmax, 1024)], dim=-1)
                        kp = torch.einsum("hnr,hro->hno", xvk @ self.vk_in[l], self.vk_out[l])
                    else:
                        kp = torch.einsum("hnr,hro->hno", curr_vg[order].reshape(8, Nmax, 1024) @ self.vk_in[0, :1024], self.vk_out[0])
                else:
                    kp = torch.einsum("hnr,hro->hno", curr_vg[order].reshape(8, Nmax, 1024) @ self.vk_in[l], self.vk_out[l])
                zk = torch.where(vslot[:, :, None], zk + kp, torch.zeros_like(zk))
                prev_vg = curr_vg
                if self.joint_kv:
                    curr_kg = torch.zeros(keep.shape[-1], 8, 128, device="cuda")
                    curr_kg.permute(1, 0, 2).scatter_(1, order[:, :, None].expand(8, Nmax, 128), zk)
                    prev_kg = curr_kg
            res.append((self._rope(self._from_z("k", l, zk), pos), self._from_z("v", l, zv), cnt[l]))
        del q
        return res, (prev_vg, prev_kg)

    @torch.no_grad()
    def decompress(self, c):
        T = c["T"]
        M = T - N_FIX
        if "tmap" in c:
            L = len(self.prefix)
            t = decode(c["tmap"], torch.full((L * 8,), M, dtype=torch.int32, device="cuda"), M).view(L, 8, M)
            hi, lo = t == 1, t == -1
        elif "bmap" in c:
            L = len(self.prefix)
            hi = decode_mask(c["bmap"], L * 8, M).view(L, 8, M)
            lo = None
        else:
            hi = _unpackbits(c["keep"], M)                                    # [L,8,M]
            lo = None
        L = hi.shape[0]
        out, prev_vg = [], None
        for gi_, e in enumerate(c["groups"]):
            lis = list(range(gi_ * LAYER_GROUP, min(L, (gi_ + 1) * LAYER_GROUP)))
            dh, prev_vg = self._dec_group(e, hi, lis, 1.0, prev_vg)
            dl = self._dec_group(c["groups_lo"][gi_], lo, lis, LOMUL)[0] if lo is not None else None
            for j, l in enumerate(lis):
                K, V, n = dh[j]
                if dl is not None:   # append coarse tier after the fine tier (attention is order-invariant over cache)
                    K2, V2, n2 = dl[j]
                    valid = torch.cat([torch.arange(K.shape[1], device="cuda")[None] < n[:, None],
                                       torch.arange(K2.shape[1], device="cuda")[None] < n2[:, None]], 1)
                    order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
                    gi = order[:, :, None].expand(-1, -1, 128)
                    K = torch.cat([K, K2], 1).gather(1, gi)
                    V = torch.cat([V, V2], 1).gather(1, gi)
                    n = n + n2
                Lm = max(1, int(n.max()))
                mask = torch.arange(Lm, device="cuda")[None, :] < n[:, None]               # [8,Lm]
                pk, pv = self.prefix[l]
                Kc = torch.cat([pk, K[None, :, :Lm].to(torch.bfloat16)], 2)
                Vc = torch.cat([pv, V[None, :, :Lm].to(torch.bfloat16)], 2)
                full_mask = torch.cat([torch.ones(8, N_FIX, dtype=torch.bool, device="cuda"), mask], 1)[None]
                out.append((Kc, Vc, full_mask))
            del dh, dl
        return out
