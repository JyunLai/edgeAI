import json
import torch
from torch import nn

from mx_quant import (
    mxfp4_fake_quantize_weight,
    mxfp6_fake_quantize_weight,
    compute_adaptquant_tile_stat,
)

PROJECTIONS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

@torch.no_grad()
def mixed_mx_quantize_matrix(matrix, t1):
    if matrix.ndim != 2:
        raise ValueError("Expected a 2D matrix.")

    rows, cols = matrix.shape

    if rows % 16 != 0 or cols % 32 != 0:
        raise ValueError(f"Matrix shape {tuple(matrix.shape)} must be divisible by 16x32.")

    original_dtype = matrix.dtype

    stat = compute_adaptquant_tile_stat(matrix)

    q4 = mxfp4_fake_quantize_weight(matrix)
    q6 = mxfp6_fake_quantize_weight(matrix)

    q4_tiles = q4.reshape(rows // 16, 16, cols // 32, 32,)

    q6_tiles = q6.reshape(rows // 16, 16, cols // 32, 32,)

    use_fp4 = stat < t1

    mixed_tiles = torch.where(
        use_fp4[:, None, :, None],
        q4_tiles,
        q6_tiles,
    )

    result = mixed_tiles.reshape(rows, cols)

    return result.to(original_dtype)

def load_threshold_config(path="adaptquant_thresholds.json"):
    with open(path, "r") as f:
        config = json.load(f)

    if config["formats"] != ["mxfp4", "mxfp6"]:
        raise ValueError("Unexpected quantization formats.")

    if config["tile_shape"] != [16, 32]:
        raise ValueError("Unexpected tile shape.")

    for projection in PROJECTIONS:
        if projection not in config["projections"]:
            raise ValueError(f"Missing threshold: {projection}")

        item = config["projections"][projection]

        for operand in ["activation", "weight"]:
            if item[operand]["t2"] != "CAP":
                raise ValueError(f"{projection}/{operand} unexpectedly selects FP8.")

    return config

@torch.no_grad()
def apply_adaptquant(model, config_path="adaptquant_thresholds.json", quantize_weights=True, quantize_activations=True,):
    if not quantize_weights and not quantize_activations:
        raise ValueError("At least one quantization mode must be enabled.")

    config = load_threshold_config(config_path)
    thresholds = config["projections"]

    handles = []
    counts = {p: 0 for p in PROJECTIONS}

    print("\nApplying AdaptQuant to Linear layers...")
    print("Quantize weights:", quantize_weights)
    print("Quantize activations:", quantize_activations)

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        projection = name.split(".")[-1]

        if projection not in thresholds:
            continue

        weight_t1 = thresholds[projection]["weight"]["t1"]
        activation_t1 = thresholds[projection]["activation"]["t1"]

        if quantize_weights:
            weight = module.weight.detach()

            quantized_weight = mixed_mx_quantize_matrix(weight, weight_t1,)

            module.weight.copy_(quantized_weight)

        if quantize_activations:
            def make_activation_hook(t1, layer_name):
                def pre_hook(module, inputs):
                    if not inputs or not isinstance(inputs[0], torch.Tensor):
                        raise RuntimeError(f"Unexpected input at {layer_name}")

                    x = inputs[0]
                    original_shape = x.shape

                    flattened = x.reshape(
                        -1,
                        original_shape[-1],
                    ).contiguous()

                    quantized = mixed_mx_quantize_matrix(
                        flattened,
                        t1,
                    )

                    return (
                        quantized.reshape(original_shape),
                        *inputs[1:],
                    )

                return pre_hook

            handle = module.register_forward_pre_hook(make_activation_hook(activation_t1, name))

            handles.append(handle)

        counts[projection] += 1

        if counts[projection] % 8 == 0:
            print(f"  {projection}: {counts[projection]} layers processed")

    total = sum(counts.values())

    if total == 0:
        raise RuntimeError("No eligible Linear layers found.")

    print("\nAdaptQuant application completed.")
    print("Total Linear layers:", total)

    for projection, count in counts.items():
        print(f"{projection}: {count}")

    return handles, counts

def test_mixed_quantization():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(42)

    x = torch.zeros(
        32, 64,
        dtype=torch.float16,
        device=device,
    )

    x[:16, :32] = 1.0

    x[:16, 32:] = 0.0
    x[0, 32] = 16.0

    x[16:, :32] = (torch.randn(16, 32, device=device) * 2)

    x[16:, 32:] = 2.0

    t1 = 1.0

    stat = compute_adaptquant_tile_stat(x)

    result = mixed_mx_quantize_matrix(x, t1)

    q4 = mxfp4_fake_quantize_weight(x)
    q6 = mxfp6_fake_quantize_weight(x)

    q4_tiles = q4.reshape(2, 16, 2, 32)
    q6_tiles = q6.reshape(2, 16, 2, 32)

    expected = torch.where(
        (stat < t1)[:, None, :, None],
        q4_tiles,
        q6_tiles,
    ).reshape_as(x)

    assert result.shape == x.shape
    assert result.dtype == x.dtype
    assert torch.isfinite(result).all()

    assert torch.equal(result, expected)

    use_fp4 = stat < t1

    assert use_fp4.any()
    assert (~use_fp4).any()

    print("Mixed MXFP4/MXFP6 unit test passed!")
    print("Device:", device)
    print("Tile statistics:")
    print(stat)
    print("FP4 tiles:", int(use_fp4.sum().item()))
    print("FP6 tiles:", int((~use_fp4).sum().item()))


if __name__ == "__main__":
    test_mixed_quantization()
