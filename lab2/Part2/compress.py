import evaluate

_orig_load_dataset = evaluate.load_dataset

def _patched_load_dataset(*args, **kwargs):
    if args and args[0] == "wikitext":
        args = ("Salesforce/wikitext",) + args[1:]

    elif kwargs.get("path") == "wikitext":
        kwargs["path"] = "Salesforce/wikitext"

    return _orig_load_dataset(*args, **kwargs)

evaluate.load_dataset = _patched_load_dataset


import torch
import torch.nn as nn
import torch.nn.functional as F

def apply_compression(model, case, tokenizer = None):
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and "lm_head" not in n]

    orig_bytes = sum(m.weight.numel() * 2 for _, m in linears)

    comp_bytes = 0

    if case == 1:
        group_size = 128
        target_bytes = orig_bytes * 0.2495

        clipping_ratios = [i / 200 for i in range(50, 201)]

        all_scores = []
        all_savings = []
        layer_meta = []

        current_bytes = 0.0

        for n, m in linears:

            w = m.weight.data

            _, err3 = fake_quantize_groups_mse(
                w, 3, group_size, clipping_ratios
            )

            _, err4 = fake_quantize_groups_mse(
                w, 4, group_size, clipping_ratios
            )

            groups_per_row = (m.in_features + group_size - 1) // group_size

            num_groups = m.out_features * groups_per_row

            group_lengths = torch.full(
                (m.out_features, groups_per_row),
                group_size,
                dtype=torch.float32
            )

            remainder = m.in_features % group_size

            if remainder != 0:
                group_lengths[:, -1] = remainder

            group_lengths = group_lengths.reshape(-1)

            delta_error = (err3 - err4).clamp_min(0)

            scores = delta_error / group_lengths

            savings = group_lengths / 8.0

            all_scores.append(scores)
            all_savings.append(savings)

            layer_meta.append({
                "out_features": m.out_features,
                "groups_per_row": groups_per_row,
            })

            current_bytes += (w.numel() * 4 / 8 + num_groups * 2)

        all_scores = torch.cat(all_scores)
        all_savings = torch.cat(all_savings)

        selected_groups = torch.zeros(
            all_scores.numel(),
            dtype=torch.bool
        )

        required_saving = max(0.0, current_bytes - target_bytes)

        if required_saving > 0:
            sorted_indices = torch.argsort(all_scores)

            cumulative_savings = torch.cumsum(
                all_savings[sorted_indices],
                dim=0
            )

            n_select = (
                torch.searchsorted(
                    cumulative_savings,
                    torch.tensor(
                        required_saving,
                        dtype=cumulative_savings.dtype
                    )
                ).item() + 1
            )

            n_select = min(n_select,sorted_indices.numel())

            selected_groups[sorted_indices[:n_select]] = True

        offset = 0

        for (n, m), meta in zip(linears, layer_meta):
            w = m.weight.data

            out_features = meta["out_features"]
            groups_per_row = meta["groups_per_row"]

            num_groups = out_features * groups_per_row

            use_3bit = selected_groups[offset:offset + num_groups].view(out_features, groups_per_row)

            offset += num_groups

            if use_3bit.all():
                dq, _ = fake_quantize_groups_mse(w, 3, group_size, clipping_ratios)

            elif not use_3bit.any():
                dq, _ = fake_quantize_groups_mse(w, 4, group_size, clipping_ratios)

            else:
                dq3, _ = fake_quantize_groups_mse(w, 3, group_size, clipping_ratios)
                dq4, _ = fake_quantize_groups_mse(w, 4, group_size, clipping_ratios)

                pad = (group_size - m.in_features % group_size) % group_size

                if pad > 0:
                    dq3 = F.pad(dq3, (0, pad))
                    dq4 = F.pad(dq4, (0, pad))

                dq3 = dq3.view(out_features, groups_per_row, group_size)
                dq4 = dq4.view(out_features, groups_per_row, group_size)

                use_3bit = use_3bit.to(w.device)

                dq = torch.where(use_3bit.unsqueeze(-1), dq3, dq4)

                dq = dq.reshape(out_features, -1)[:, :m.in_features]

            w.copy_(dq.to(w.dtype))

        comp_bytes = (current_bytes - all_savings[selected_groups].sum().item())

    elif case == 2:
        if tokenizer is None:
            raise ValueError("Case 2 GPTQ requires a tokenizer.")

        group_size = 512

        calib_batches = get_calibration_batches(
            tokenizer,
            nsamples=32,
            seqlen=512,
            batch_size=4
        )

        decoder_layers = model.model.layers

        layers_per_group = 6

        device = next(model.parameters()).device

        for start_layer in range(0, len(decoder_layers), layers_per_group):

            end_layer = min(start_layer + layers_per_group, len(decoder_layers))

            selected_linears = [(n, m) for n, m in linears if any(n.startswith(f"model.layers.{i}.") for i in range(start_layer, end_layer))]

            hessians = collect_gptq_hessians(
                model,
                selected_linears,
                calib_batches,
                device
            )

            for n, m in selected_linears:
                w = m.weight.data

                qweight = gptq_quantize_weight(
                    w,
                    hessians[n],
                    bits=3,
                    group_size=group_size,
                    damp=0.01,
                    blocksize=128
                )

                w.copy_(qweight)

                del hessians[n]
                del qweight

            del hessians

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for n, m in linears:
            num_groups = (m.out_features * ((m.in_features + group_size - 1) // group_size))

            comp_bytes += (m.weight.numel() * 3 / 8 + num_groups * 2)


    elif case == 3:
        if tokenizer is None:
            raise ValueError("Case 3 requires a tokenizer for GPTQ calibration.")

        group_size = 256
        rank_ratio = 0.34

        nsamples = 32
        seqlen = 512
        batch_size = 4

        layers_per_group = 6

        svd_layer_indices = {3, 9, 15, 21, 27, 33}

        svd_proj_names = {
            "gate_proj",
            "up_proj",
        }

        calib_batches = get_calibration_batches(
            tokenizer,
            nsamples=nsamples,
            seqlen=seqlen,
            batch_size=batch_size
        )

        decoder_layers = model.model.layers
        device = next(model.parameters()).device

        for start_layer in range(0, len(decoder_layers), layers_per_group):
            end_layer = min(start_layer + layers_per_group, len(decoder_layers))

            selected_linears = [(n, m) for n, m in linears if any(n.startswith(f"model.layers.{i}.") for i in range(start_layer, end_layer))]

            svd_linears = []
            gptq_linears = []

            for n, m in selected_linears:
                parts = n.split(".")

                layer_idx = int(parts[2])
                proj_name = parts[-1]

                if (layer_idx in svd_layer_indices and proj_name in svd_proj_names):
                    svd_linears.append((n, m))

                else:
                    gptq_linears.append((n, m))

            for n, m in svd_linears:
                w = m.weight.data

                rank = max(1, int(min(m.in_features, m.out_features) * rank_ratio))

                w.copy_(apply_svd(w, rank))

            hessians = collect_gptq_hessians(
                model,
                gptq_linears,
                calib_batches,
                device
            )

            for n, m in gptq_linears:
                w = m.weight.data

                qweight = gptq_quantize_weight(
                    w,
                    hessians[n],
                    bits=8,
                    group_size=group_size,
                    damp=0.01,
                    blocksize=128
                )

                w.copy_(qweight)

                del hessians[n]
                del qweight

            del hessians

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for n, m in linears:
            parts = n.split(".")

            layer_idx = int(parts[2])
            proj_name = parts[-1]

            is_svd = (layer_idx in svd_layer_indices and proj_name in svd_proj_names)

            if is_svd:
                rank = max(1, int(min(m.in_features, m.out_features) * rank_ratio))

                comp_bytes += (rank * (m.in_features + m.out_features) * 2)

            else:
                num_groups = (m.out_features * ((m.in_features + group_size - 1) // group_size))

                comp_bytes += (m.weight.numel() + num_groups * 2)


    elif case == 4:
        if tokenizer is None:
            raise ValueError("Case 4 requires a tokenizer for calibration.")

        group_size = 128
        bits = 3
        sparsity = 0.59

        layers_per_group = 6

        calib_batches = get_calibration_batches(
            tokenizer,
            nsamples=32,
            seqlen=512,
            batch_size=4
        )

        decoder_layers = model.model.layers
        device = next(model.parameters()).device

        for start_layer in range(0, len(decoder_layers), layers_per_group):
            end_layer = min(start_layer + layers_per_group, len(decoder_layers))

            selected_linears = [(n, m) for n, m in linears if any(n.startswith(f"model.layers.{i}.") for i in range(start_layer, end_layer))]

            hessians = collect_gptq_hessians(
                model,
                selected_linears,
                calib_batches,
                device
            )

            for n, m in selected_linears:
                w = m.weight.data

                qweight = sparse_gptq_quantize_weight(
                    w,
                    hessians[n],
                    bits=bits,
                    group_size=group_size,
                    sparsity=sparsity,
                    damp=0.01,
                    blocksize=128
                )

                w.copy_(qweight)

                del qweight
                del hessians[n]

            del hessians

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for n, m in linears:
            numel = m.weight.numel()

            prune_count = int(round(numel * sparsity))

            nonzero_count = numel - prune_count

            num_groups = (m.out_features * ((m.in_features + group_size - 1) // group_size))

            mask_bytes = numel / 8

            nz_bytes = nonzero_count * bits / 8

            scale_bytes = num_groups * 2

            comp_bytes += (mask_bytes + nz_bytes + scale_bytes)

    else:
        raise ValueError(f"Unsupported case: {case}")

    model._orig_bytes = orig_bytes
    model._comp_bytes = comp_bytes

def get_compression_rate(model):
    if not hasattr(model, "_orig_bytes"):
        return 0.0

    return 1.0 - (model._comp_bytes / model._orig_bytes)

def get_calibration_batches(tokenizer, nsamples=32, seqlen=512, batch_size=4):
    ds = evaluate.load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="train"
    )

    text = "\n\n".join(ds["text"])

    ids = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).input_ids.squeeze(0)

    if ids.numel() <= seqlen:
        raise ValueError("Not enough calibration tokens.")

    generator = torch.Generator()
    generator.manual_seed(0)

    max_start = ids.numel() - seqlen

    starts = torch.randint(
        0,
        max_start,
        (nsamples,),
        generator=generator
    )

    samples = [ids[start:start + seqlen].clone() for start in starts.tolist()]

    batches = []

    for i in range(0, nsamples, batch_size):
        batch = samples[i:i + batch_size]

        batches.append(torch.stack(batch))

    return batches

@torch.no_grad()
def collect_gptq_hessians(model, selected_linears, calib_batches, device):
    hessians = {}
    handles = []

    for name, module in selected_linears:
        hessians[name] = torch.zeros(
            module.in_features,
            module.in_features,
            dtype=torch.float32,
            device="cpu"
        )

        def make_hook(layer_name):
            def hook(module, inputs):
                x = inputs[0].detach()

                x = x.reshape(-1,x.shape[-1]).float()

                gram = x.T @ x

                hessians[layer_name].add_(gram.cpu())

            return hook

        handles.append(module.register_forward_pre_hook(make_hook(name)))

    total_tokens = 0

    try:
        model.model.eval()

        for batch in calib_batches:
            batch = batch.to(device)

            model.model(
                input_ids=batch,
                use_cache=False
            )

            total_tokens += batch.numel()

    finally:
        for handle in handles:
            handle.remove()

    if total_tokens == 0:
        raise RuntimeError("No calibration tokens were processed.")

    for name in hessians:
        hessians[name].div_(total_tokens)

    return hessians

@torch.no_grad()
def gptq_quantize_weight(weight, hessian_cpu, bits=3, group_size=512, damp=0.01, blocksize=128):
    device = weight.device

    W = weight.detach().float().clone()

    H = hessian_cpu.to(device=device,dtype=torch.float32)

    columns = W.shape[1]

    q_max = (1 << (bits - 1)) - 1

    H = (H + H.T) * 0.5

    dead = H.diagonal() <= 1e-12

    if dead.any():
        dead_indices = torch.where(dead)[0]

        H[dead_indices, :] = 0
        H[:, dead_indices] = 0

        H[dead_indices, dead_indices] = 1

        W[:, dead_indices] = 0

    average_diag = (H.diagonal().mean().clamp(min=1e-8))

    H.diagonal().add_(damp * average_diag)

    chol = torch.linalg.cholesky(H)

    Hinv = torch.cholesky_inverse(chol)

    del H
    del chol

    Hinv = torch.linalg.cholesky(
        Hinv,
        upper=True
    )

    num_groups = (columns + group_size - 1) // group_size

    scales = torch.zeros(
        W.shape[0],
        num_groups,
        device=device,
        dtype=torch.float32
    )

    clipping_ratios = [i / 100 for i in range(50, 101)]

    for g in range(num_groups):
        start = g * group_size

        end = min(start + group_size,columns)

        x = W[:, start:end]

        max_abs = x.abs().amax(
            dim=1,
            keepdim=True
        ).clamp(min=1e-8)

        best_error = torch.full_like(
            max_abs,
            float("inf")
        )

        best_scale = torch.ones_like(max_abs)

        for ratio in clipping_ratios:

            scale = (max_abs * ratio / q_max).clamp(min=1e-8)

            q = torch.round(x / scale).clamp(-q_max, q_max)

            dq = q * scale

            error = ((x - dq) ** 2).sum(dim=1, keepdim=True)

            better = error < best_error

            best_error = torch.where(
                better,
                error,
                best_error
            )

            best_scale = torch.where(
                better,
                scale,
                best_scale
            )

        scales[:, g] = best_scale.squeeze(1)

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)

        W1 = W[:, i1:i2].clone()

        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)

        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(i2 - i1):
            column = i1 + i

            w = W1[:, i]

            d = Hinv1[i, i].clamp(min=1e-8)

            group_idx = column // group_size

            scale = scales[:, group_idx]

            q = torch.round(w / scale).clamp(-q_max, q_max) * scale

            Q1[:, i] = q

            err = (w - q) / d

            W1[:, i:] -= (err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0))

            Err1[:, i] = err

        W[:, i1:i2] = Q1

        if i2 < columns:
            W[:, i2:] -= (Err1 @ Hinv[i1:i2, i2:])

    return W.to(weight.dtype)

@torch.no_grad()
def sparse_gptq_quantize_weight(weight, hessian_cpu, bits=3, group_size=128, sparsity=0.59, damp=0.01, blocksize=128):
    device = weight.device

    W = weight.detach().float().clone()

    H = hessian_cpu.to(device=device,dtype=torch.float32)

    columns = W.shape[1]

    q_max = (1 << (bits - 1)) - 1

    H = (H + H.T) * 0.5

    dead = H.diagonal() <= 1e-12

    if dead.any():
        dead_indices = torch.where(dead)[0]

        H[dead_indices, :] = 0
        H[:, dead_indices] = 0

        H[dead_indices, dead_indices] = 1

        W[:, dead_indices] = 0

    average_diag = (H.diagonal().mean().clamp(min=1e-8))

    H.diagonal().add_(damp * average_diag)

    chol = torch.linalg.cholesky(H)

    Hinv_full = torch.cholesky_inverse(chol)

    del H
    del chol

    diag_hinv = torch.diagonal(
        Hinv_full
    ).clamp(min=1e-8)

    scores = (W.square() / diag_hinv.unsqueeze(0))

    prune_count = int(round(W.numel() * sparsity))

    if prune_count > 0:
        prune_indices = torch.topk(
            scores.reshape(-1),
            k=prune_count,
            largest=False,
            sorted=False
        ).indices

        mask = torch.ones(
            W.numel(),
            dtype=torch.bool,
            device=device
        )

        mask[prune_indices] = False

        mask = mask.view_as(W)

        del prune_indices

    else:
        mask = torch.ones_like(
            W,
            dtype=torch.bool
        )

    del scores

    Hinv = torch.linalg.cholesky(
        Hinv_full,
        upper=True
    )

    del Hinv_full

    num_groups = (columns + group_size - 1) // group_size

    scales = torch.zeros(
        W.shape[0],
        num_groups,
        dtype=torch.float32,
        device=device
    )

    clipping_ratios = [i / 100 for i in range(50, 101)]

    for g in range(num_groups):
        start = g * group_size
        end = min(start + group_size, columns)

        x = W[:, start:end]

        keep = mask[:, start:end]

        max_abs = (
            x.abs()
            .masked_fill(~keep, 0)
            .amax(dim=1, keepdim=True)
            .clamp(min=1e-8)
        )

        best_error = torch.full_like(
            max_abs,
            float("inf")
        )

        best_scale = torch.ones_like(
            max_abs
        )

        for ratio in clipping_ratios:
            scale = (max_abs * ratio / q_max).clamp(min=1e-8)

            q = torch.round(
                x / scale
            ).clamp(-q_max, q_max)

            dq = q * scale

            error = (((x - dq) ** 2) * keep.float()).sum(dim=1, keepdim=True)

            better = error < best_error

            best_error = torch.where(
                better,
                error,
                best_error
            )

            best_scale = torch.where(
                better,
                scale,
                best_scale
            )

        scales[:, g] = best_scale.squeeze(1)

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)

        W1 = W[:, i1:i2].clone()

        Q1 = torch.zeros_like(W1)

        Err1 = torch.zeros_like(W1)

        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(i2 - i1):
            column = i1 + i

            w = W1[:, i]

            d = Hinv1[i, i].clamp(min=1e-8)

            group_idx = column // group_size

            scale = scales[:, group_idx]

            q = torch.round(
                w / scale
            ).clamp(-q_max, q_max) * scale

            keep = mask[:, column]

            q = torch.where(
                keep,
                q,
                torch.zeros_like(q)
            )

            Q1[:, i] = q

            err = (w - q) / d

            W1[:, i:] -= (err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0))

            Err1[:, i] = err

        W[:, i1:i2] = Q1

        if i2 < columns:
            W[:, i2:] -= (Err1 @ Hinv[i1:i2, i2:])

    return W.to(weight.dtype)

def fake_quantize_groups_mse(w, bitwidth, group_size, clipping_ratios):
    oc, ic = w.shape

    pad = (group_size - ic % group_size) % group_size

    x = w.float()

    if pad > 0:
        x = F.pad(x, (0, pad))

    x = x.view(oc, -1, group_size)

    q_max = (1 << (bitwidth - 1)) - 1

    max_abs = x.abs().amax(
        dim=-1,
        keepdim=True
    ).clamp(min=1e-8)

    best_error = torch.full_like(
        max_abs,
        float("inf")
    )

    best_scale = torch.ones_like(max_abs)

    for ratio in clipping_ratios:

        scale = (
            max_abs * ratio / q_max
        ).clamp(min=1e-8)

        q = torch.round(
            x / scale
        ).clamp(-q_max, q_max)

        dq = q * scale

        error = (
            (x - dq) ** 2
        ).sum(dim=-1, keepdim=True)

        better = error < best_error

        best_error = torch.where(
            better,
            error,
            best_error
        )

        best_scale = torch.where(
            better,
            scale,
            best_scale
        )

    q = torch.round(
        x / best_scale
    ).clamp(-q_max, q_max)

    dq = q * best_scale

    group_errors = (
        best_error.squeeze(-1)
        .reshape(-1)
        .detach()
        .cpu()
    )

    dq = dq.reshape(oc, -1)

    if pad > 0:
        dq = dq[:, :-pad]

    return dq.to(w.dtype), group_errors

def fake_quantize_mse(w, bitwidth, group_size):

    oc, ic = w.shape

    pad = (group_size - ic % group_size) % group_size

    x = w.float()

    if pad > 0:
        x = F.pad(x, (0, pad))

    x = x.view(oc, -1, group_size)

    q_max = (1 << (bitwidth - 1)) - 1

    max_abs = x.abs().amax(
        dim=-1,
        keepdim=True
    ).clamp(min=1e-8)

    clipping_ratios = [i / 200 for i in range(50, 201)]

    best_error = None
    best_scale = None

    for ratio in clipping_ratios:

        scale = (
            max_abs * ratio / q_max
        ).clamp(min=1e-8)

        q = torch.round(
            x / scale
        ).clamp(-q_max, q_max)

        dq = q * scale

        error = (
            (x - dq) ** 2
        ).sum(dim=-1, keepdim=True)

        if best_error is None:

            best_error = error
            best_scale = scale

        else:

            better = error < best_error

            best_error = torch.where(
                better,
                error,
                best_error
            )

            best_scale = torch.where(
                better,
                scale,
                best_scale
            )

    q = torch.round(
        x / best_scale
    ).clamp(-q_max, q_max)

    dq = q * best_scale

    mse = (
        (x - dq) ** 2
    ).sum() / w.numel()

    dq = dq.reshape(oc, -1)

    if pad > 0:
        dq = dq[:, :-pad]

    return dq.to(w.dtype), mse.item()

def fake_quantize(w, bitwidth, group_size):

    oc, ic = w.shape

    pad = (group_size - ic % group_size) % group_size

    if pad > 0:
        w = F.pad(w, (0, pad))

    w_grouped = w.view(
        oc, -1, group_size
    )

    q_max = (1 << (bitwidth - 1)) - 1

    scale = (
        w_grouped.abs()
        .amax(dim=-1, keepdim=True)
        .clamp(min=1e-5)
        / q_max
    )

    w_q = torch.round(
        w_grouped / scale
    ).clamp(-q_max, q_max)

    w_dq = w_q * scale

    w_dq = w_dq.view(oc, -1)

    if pad > 0:
        w_dq = w_dq[:, :-pad]

    return w_dq

def apply_svd(w, rank):

    U, S, Vh = torch.linalg.svd(
        w.float(),
        full_matrices=False
    )

    U_r = U[:, :rank]
    S_r = S[:rank]
    Vh_r = Vh[:rank, :]

    w_approx = torch.mm(
        U_r,
        S_r.unsqueeze(1) * Vh_r
    )

    return w_approx.to(w.dtype)

def apply_pruning(w, sparsity):

    k = int(w.numel() * sparsity)

    if k == 0:
        return w

    threshold = torch.kthvalue(
        w.abs().view(-1),
        k
    ).values

    mask = w.abs() > threshold

    return w * mask
