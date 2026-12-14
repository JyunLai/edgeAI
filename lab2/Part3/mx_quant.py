import torch
import torch.nn.functional as F


@torch.no_grad()
def mxfp4_fake_quantize_weight(weight):
    if weight.ndim != 2:
        raise ValueError(f"Expected a 2D weight matrix, got {weight.ndim}D")

    if not torch.is_floating_point(weight):
        raise TypeError("Weight must be a floating-point tensor.")

    original_dtype = weight.dtype

    x = weight.detach().to(torch.float32)

    out_features, in_features = x.shape

    block_size = 32

    pad_size = (-in_features) % block_size

    if pad_size > 0:
        x = F.pad(x, (0, pad_size))

    padded_features = x.shape[1]

    blocks = x.reshape(
        out_features,
        padded_features // block_size,
        block_size
    )

    amax = blocks.abs().amax(dim=-1)

    safe_amax = torch.where(
        amax > 0,
        amax,
        torch.ones_like(amax)
    )

    scale_exp = (torch.floor(torch.log2(safe_amax)) - 2)

    scale_exp = scale_exp.clamp(-127, 127)

    scales = torch.exp2(scale_exp)

    scales = torch.where(
        amax > 0,
        scales,
        torch.ones_like(scales)
    )

    normalized = blocks / scales.unsqueeze(-1)

    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=weight.device
    )

    magnitudes = normalized.abs()

    distances = (magnitudes.unsqueeze(-1) - levels).abs()

    min_distance = distances.amin(
        dim=-1,
        keepdim=True
    )

    is_tied = distances == min_distance

    code_indices = torch.arange(
        8,
        device=weight.device
    )

    even_candidates = (is_tied & (code_indices.remainder(2) == 0))

    has_even_candidate = even_candidates.any(dim=-1)

    selected_even = even_candidates.to(torch.int64).argmax(dim=-1)

    selected_nearest = distances.argmin(dim=-1)

    selected_indices = torch.where(
        has_even_candidate,
        selected_even,
        selected_nearest
    )

    quantized_magnitude = levels[selected_indices]

    dequantized = (torch.sign(normalized) * quantized_magnitude * scales.unsqueeze(-1))

    dequantized = dequantized.reshape(
        out_features,
        padded_features
    )

    if pad_size > 0:
        dequantized = dequantized[:, :-pad_size]

    return dequantized.to(original_dtype)


@torch.no_grad()
def mxfp6_fake_quantize_weight(weight):
    """
    OCP MXFP6 E2M3 fake quantization.

    - Block size: 32
    - Shared scale: E8M0
    - Element format: E2M3
    - Rounding: nearest, ties to even
    """

    if weight.ndim != 2:
        raise ValueError("Expected a 2D weight matrix.")

    if not torch.is_floating_point(weight):
        raise TypeError("Weight must be floating point.")

    original_dtype = weight.dtype

    x = weight.detach().float()

    out_features, in_features = x.shape

    block_size = 32

    pad_size = (-in_features) % block_size

    if pad_size > 0:
        x = F.pad(x, (0, pad_size))

    blocks = x.reshape(
        out_features,
        -1,
        block_size
    )

    # E2M3 positive representable values.
    levels_list = [0.0]

    # Subnormal values: 0.125 to 0.875
    levels_list += [
        i / 8 for i in range(1, 8)
    ]

    # Normal values: 1.0 to 1.875
    levels_list += [
        1.0 + i / 8 for i in range(8)
    ]

    # Normal values: 2.0 to 3.75
    levels_list += [
        2.0 + i / 4 for i in range(8)
    ]

    # Normal values: 4.0 to 7.5
    levels_list += [
        4.0 + i / 2 for i in range(8)
    ]

    levels = torch.tensor(
        levels_list,
        dtype=torch.float32,
        device=weight.device
    )

    amax = blocks.abs().amax(
        dim=-1,
        keepdim=True
    )

    safe_amax = torch.where(
        amax > 0,
        amax,
        torch.ones_like(amax)
    )

    # floor(log2(7.5)) = 2
    scale_exp = (
        torch.floor(torch.log2(safe_amax)) - 2
    ).clamp(-127, 127)

    scales = torch.exp2(scale_exp)

    scales = torch.where(
        amax > 0,
        scales,
        torch.ones_like(scales)
    )

    normalized = blocks / scales

    magnitudes = normalized.abs().contiguous()

    # Boundaries between adjacent representable values.
    midpoints = (
        levels[:-1] + levels[1:]
    ) * 0.5

    # Find the nearest interval without expanding
    # every element into 32 candidate distances.
    selected_indices = torch.bucketize(
        magnitudes,
        midpoints,
    )

    safe_indices = selected_indices.clamp(
        max=midpoints.numel() - 1
    )

    # At an exact midpoint, choose the even code index.
    is_tie = (
        (selected_indices < midpoints.numel())
        & (magnitudes == midpoints[safe_indices])
    )

    round_up = (
        is_tie
        & (selected_indices.remainder(2) == 1)
    )

    selected_indices = (
        selected_indices + round_up.to(torch.int64)
    )

    quantized = levels[selected_indices]

    dequantized = (
        torch.sign(normalized)
        * quantized
        * scales
    )

    dequantized = dequantized.reshape(
        out_features,
        -1
    )

    if pad_size > 0:
        dequantized = dequantized[:, :-pad_size]

    return dequantized.to(original_dtype)


def test_mxfp4():

    device = ( "cuda" if torch.cuda.is_available() else "cpu")

    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=device
    )

    x = torch.cat([levels, -levels, levels, -levels]).reshape(1, 32)

    y = mxfp4_fake_quantize_weight(x)

    assert torch.equal(x, y), (
        "E2M1 representable values should remain unchanged."
    )

    ties = torch.zeros(
        1, 32,
        dtype=torch.float32,
        device=device
    )

    ties[0, :8] = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0],
        device=device
    )

    expected = torch.tensor(
        [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0],
        device=device
    )

    tie_result = mxfp4_fake_quantize_weight(ties)

    assert torch.equal(
        tie_result[0, :8],
        expected
    ), "Round-to-nearest, ties-to-even test failed."

    random_weight = torch.randn(
        3, 77,
        dtype=torch.float16,
        device=device
    ) * 2

    random_result = mxfp4_fake_quantize_weight(
        random_weight
    )

    assert random_result.shape == random_weight.shape
    assert random_result.dtype == random_weight.dtype
    assert torch.isfinite(random_result).all()

    assert not torch.equal(
        random_weight,
        random_result
    ), "Random weights should be quantized."

    print("MXFP4 unit tests passed!")
    print("Device:", device)
    print("Input shape:", tuple(random_weight.shape))
    print("Output shape:", tuple(random_result.shape))
    print(
        "Mean absolute error:",
        (random_weight - random_result).abs().mean().item()
    )


def test_mxfp6():
    device = ("cuda" if torch.cuda.is_available() else "cpu")

    levels = [0.0]
    levels += [i / 8 for i in range(1, 8)]
    levels += [1.0 + i / 8 for i in range(8)]
    levels += [2.0 + i / 4 for i in range(8)]
    levels += [4.0 + i / 2 for i in range(8)]

    x = torch.tensor(
        levels,
        dtype=torch.float32,
        device=device
    ).reshape(1, 32)

    y = mxfp6_fake_quantize_weight(x)

    assert torch.allclose(x, y, atol=0, rtol=0), (
        "E2M3 representable values should remain unchanged."
    )

    random_weight = torch.randn(
        3, 77,
        dtype=torch.float16,
        device=device
    ) * 2

    result = mxfp6_fake_quantize_weight(random_weight)

    assert result.shape == random_weight.shape
    assert result.dtype == random_weight.dtype
    assert torch.isfinite(result).all()

    print("MXFP6 unit tests passed!")
    print(
        "Mean absolute error:",
        (random_weight - result).abs().mean().item()
    )


@torch.no_grad()
def compute_adaptquant_tile_stat(matrix):
    if matrix.ndim != 2:
        raise ValueError("Expected a 2D matrix.")

    rows, cols = matrix.shape

    tile_rows = 16
    tile_cols = 32

    if rows % tile_rows != 0:
        raise ValueError("Number of rows must be divisible by 16.")

    if cols % tile_cols != 0:
        raise ValueError("Number of columns must be divisible by 32.")

    x = matrix.float()

    tiles = x.reshape(
        rows // tile_rows,
        tile_rows,
        cols // tile_cols,
        tile_cols
    ).permute(0, 2, 1, 3)

    amax = tiles.abs().amax(dim=(-2, -1))

    rms = tiles.square().mean(dim=(-2, -1)).sqrt()

    stat = torch.log2(
        amax.clamp(min=1e-30)
        / rms.clamp(min=1e-30)
    )

    return stat

if __name__ == "__main__":
    test_mxfp4()
    test_mxfp6()
