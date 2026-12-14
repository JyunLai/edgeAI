import torch
import torch.nn.functional as F


def _round_e2m1(x):
    """Round to E2M1, nearest with ties to even."""
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=x.device,
    )

    magnitude = x.abs()
    distances = (magnitude.unsqueeze(-1) - levels).abs()

    min_distance = distances.amin(dim=-1, keepdim=True)
    tied = distances == min_distance

    codes = torch.arange(8, device=x.device)
    even_candidates = tied & (codes.remainder(2) == 0)

    has_even = even_candidates.any(dim=-1)
    selected_even = even_candidates.to(torch.int64).argmax(dim=-1)
    selected_nearest = distances.argmin(dim=-1)

    selected = torch.where(
        has_even,
        selected_even,
        selected_nearest,
    )

    return torch.sign(x) * levels[selected]


@torch.no_grad()
def nvfp4_fake_quantize_1d(weight):
    """
    NVFP4 fake quantization with 1D row-wise scaling.

    - Element format: E2M1
    - Block size: 16
    - Block scale: E4M3
    - Global scale: FP32

    Input: 2D matrix [rows, cols].
    Output: dequantized matrix, same shape and dtype.
    """
    if weight.ndim != 2:
        raise ValueError("Expected a 2D matrix.")

    if not torch.is_floating_point(weight):
        raise TypeError("Input must be floating point.")

    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError(
            "This PyTorch version does not support float8_e4m3fn."
        )

    original_dtype = weight.dtype
    x = weight.detach().float()

    rows, cols = x.shape
    block_size = 16

    pad_size = (-cols) % block_size
    if pad_size:
        x = F.pad(x, (0, pad_size))

    padded_cols = x.shape[1]

    blocks = x.reshape(
        rows,
        padded_cols // block_size,
        block_size,
    )

    global_amax = x.abs().amax()

    if global_amax == 0:
        return torch.zeros_like(weight)

    # NVFP4 global FP32 scale.
    global_scale = global_amax / (448.0 * 6.0)

    # One E4M3 block scale for every 16 values.
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)

    block_scale_fp32 = (
        (block_amax / 6.0) / global_scale
    )

    # Encode block scales in E4M3, then dequantize them.
    block_scale = (
        block_scale_fp32
        .to(torch.float8_e4m3fn)
        .float()
    )

    # A scale that underflows to zero makes its entire block zero.
    safe_block_scale = torch.where(
        block_scale > 0,
        block_scale,
        torch.ones_like(block_scale),
    )

    normalized = blocks / (
        global_scale * safe_block_scale
    )

    quantized = _round_e2m1(normalized)

    dequantized = (
        quantized
        * safe_block_scale
        * global_scale
    )

    # Restore zero blocks that had an underflowed E4M3 scale.
    dequantized = torch.where(
        block_scale > 0,
        dequantized,
        torch.zeros_like(dequantized),
    )

    dequantized = dequantized.reshape(rows, padded_cols)

    if pad_size:
        dequantized = dequantized[:, :-pad_size]

    return dequantized.to(original_dtype)


def test_nvfp4():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=device,
    )

    # The block maximum is 6, so the global and block scales
    # should preserve these E2M1 values exactly.
    x = torch.cat([levels, -levels]).reshape(1, 16)

    y = nvfp4_fake_quantize_1d(x)

    assert torch.allclose(x, y, atol=1e-6, rtol=0), (
        "Representable E2M1 values should remain unchanged."
    )

    random_weight = torch.randn(
        3, 77,
        dtype=torch.float16,
        device=device,
    ) * 2

    result = nvfp4_fake_quantize_1d(random_weight)

    assert result.shape == random_weight.shape
    assert result.dtype == random_weight.dtype
    assert torch.isfinite(result).all()
    assert not torch.equal(random_weight, result)

    print("NVFP4 unit tests passed!")
    print("Device:", device)
    print("Input shape:", tuple(random_weight.shape))
    print("Output shape:", tuple(result.shape))
    print(
        "Mean absolute error:",
        (random_weight - result).abs().mean().item(),
    )


if __name__ == "__main__":
    test_nvfp4()
