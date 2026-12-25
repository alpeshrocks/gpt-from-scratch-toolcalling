"""Loader for standalone `quant-export/v1` weight exports.

Exports consist of a `manifest.json` file describing the exported layers and a
`weights.npz` archive containing weight tensors, scales, and optional zero-point
or smoothing vectors. This module validates and applies those exports without
depending on any sibling repository.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from pydantic import BaseModel, ConfigDict, field_validator
from torch import Tensor, nn

from scratchgpt.model.gpt import GPT
from scratchgpt.quantize import dequantize_tensor, quantize_tensor

SCHEMA_VERSION = "quant-export/v1"


class QuantExportLayerSpec(BaseModel):
    """Schema for one layer entry in `manifest.json`."""

    model_config = ConfigDict(extra="ignore")

    name: str
    shape: tuple[int, int]
    weight_key: str
    scale_key: str
    smooth_key: str | None = None
    zero_key: str | None = None
    mse: float

    @field_validator("shape")
    @classmethod
    def _validate_shape(cls, value: tuple[int, int]) -> tuple[int, int]:
        rows, cols = value
        if rows <= 0 or cols <= 0:
            raise ValueError(f"layer shape dimensions must be positive, got {value}")
        return value

    @field_validator("mse")
    @classmethod
    def _validate_mse(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"layer mse must be finite and non-negative, got {value}")
        return value


class QuantExportManifest(BaseModel):
    """Top-level schema for `quant-export/v1` `manifest.json`."""

    model_config = ConfigDict(extra="ignore")

    schema_version: Literal["quant-export/v1"]
    method: str
    bits: int
    group_size: int | None
    source_model: str
    layers: list[QuantExportLayerSpec]

    @field_validator("bits")
    @classmethod
    def _validate_bits(cls, value: int) -> int:
        if not 1 <= value <= 16:
            raise ValueError(f"bits must be between 1 and 16, got {value}")
        return value

    @field_validator("group_size")
    @classmethod
    def _validate_group_size(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError(f"group_size must be positive when set, got {value}")
        return value


@dataclass(frozen=True)
class QuantExportLayer:
    """Validated tensors for a single exported linear weight."""

    spec: QuantExportLayerSpec
    weight: Tensor
    scale: Tensor
    zero: Tensor | None = None
    smooth: Tensor | None = None


@dataclass(frozen=True)
class QuantExport:
    """Loaded `quant-export/v1` archive keyed by layer name."""

    manifest: QuantExportManifest
    layers: dict[str, QuantExportLayer]


def _require_finite(array: npt.NDArray[np.generic], key: str) -> None:
    if not np.all(np.isfinite(array)):
        raise ValueError(f"array {key!r} contains non-finite values")


def _expand_param(param: Tensor, target_shape: tuple[int, int], key: str) -> Tensor:
    rows, cols = target_shape
    if param.ndim == 0:
        return param.expand(target_shape)
    if param.ndim == 1 and param.shape[0] == rows:
        return param[:, None].expand(target_shape)
    if param.ndim == 2:
        if param.shape == target_shape:
            return param
        if param.shape[0] == rows and param.shape[1] > 0 and cols % param.shape[1] == 0:
            return param.repeat_interleave(cols // param.shape[1], dim=1)
    raise ValueError(
        f"array {key!r} with shape {tuple(param.shape)} is incompatible with weight shape "
        f"{target_shape}"
    )


def _load_weight_tensor(
    raw_weight: npt.NDArray[np.generic],
    scale: Tensor,
    zero: Tensor | None,
    spec: QuantExportLayerSpec,
) -> Tensor:
    if tuple(raw_weight.shape) != spec.shape:
        raise ValueError(
            f"layer {spec.name!r} weight {spec.weight_key!r} has shape {tuple(raw_weight.shape)}, "
            f"expected {spec.shape}"
        )
    if np.issubdtype(raw_weight.dtype, np.floating):
        return torch.from_numpy(raw_weight.astype(np.float32, copy=True))
    if np.issubdtype(raw_weight.dtype, np.integer):
        weight = torch.from_numpy(raw_weight.astype(np.float32, copy=True))
        expanded_scale = _expand_param(scale, spec.shape, spec.scale_key)
        if zero is not None:
            zero_key = spec.zero_key or "zero"
            weight = weight - _expand_param(zero, spec.shape, zero_key)
        result = weight * expanded_scale
        if not torch.isfinite(result).all():
            raise ValueError(
                f"dequantized weight for layer {spec.name!r} contains non-finite values"
            )
        return result
    raise ValueError(
        f"layer {spec.name!r} weight {spec.weight_key!r} has unsupported dtype {raw_weight.dtype}"
    )


def load_quant_export(export_dir: Path) -> QuantExport:
    """Load and validate a `quant-export/v1` export directory.

    Float weight arrays are loaded directly as float32 tensors. Integer weight
    arrays are dequantized using `scale` and optional `zero`. If `smooth_key` is
    present, the smoothing vector is validated and preserved on the returned
    `QuantExportLayer` without rescaling `weight`.
    """
    manifest_path = export_dir / "manifest.json"
    weights_path = export_dir / "weights.npz"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing manifest file: {manifest_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing weights archive: {weights_path}")

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, dict):
        raise ValueError("manifest.json must contain a JSON object")
    if raw_manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {raw_manifest.get('schema_version')!r}, "
            f"expected {SCHEMA_VERSION!r}"
        )
    manifest = QuantExportManifest.model_validate(raw_manifest)

    layers: dict[str, QuantExportLayer] = {}
    with np.load(weights_path, allow_pickle=False) as archive:
        available = set(archive.files)
        for spec in manifest.layers:
            if spec.name in layers:
                raise ValueError(f"duplicate layer name in manifest: {spec.name!r}")
            for required_key in (spec.weight_key, spec.scale_key):
                if required_key not in available:
                    raise ValueError(
                        f"missing archive key {required_key!r} for layer {spec.name!r}"
                    )
            if spec.zero_key is not None and spec.zero_key not in available:
                raise ValueError(f"missing archive key {spec.zero_key!r} for layer {spec.name!r}")
            if spec.smooth_key is not None and spec.smooth_key not in available:
                raise ValueError(f"missing archive key {spec.smooth_key!r} for layer {spec.name!r}")

            raw_weight = archive[spec.weight_key]
            raw_scale = archive[spec.scale_key]
            _require_finite(raw_weight, spec.weight_key)
            _require_finite(raw_scale, spec.scale_key)
            scale_tensor = torch.from_numpy(raw_scale.astype(np.float32, copy=True))

            zero_tensor: Tensor | None = None
            if spec.zero_key is not None:
                raw_zero = archive[spec.zero_key]
                _require_finite(raw_zero, spec.zero_key)
                zero_tensor = torch.from_numpy(raw_zero.astype(np.float32, copy=True))

            smooth_tensor: Tensor | None = None
            if spec.smooth_key is not None:
                raw_smooth = archive[spec.smooth_key]
                _require_finite(raw_smooth, spec.smooth_key)
                smooth_tensor = torch.from_numpy(raw_smooth.astype(np.float32, copy=True))

            weight_tensor = _load_weight_tensor(raw_weight, scale_tensor, zero_tensor, spec)
            layers[spec.name] = QuantExportLayer(
                spec=spec,
                weight=weight_tensor,
                scale=scale_tensor,
                zero=zero_tensor,
                smooth=smooth_tensor,
            )

    return QuantExport(manifest=manifest, layers=layers)


def apply_quant_export_to_model(model: GPT, export: QuantExport) -> list[str]:
    """Copy matching 2D linear weights from `export` into `model`.

    Matches either full parameter names (`blocks.0.attn.qkv.weight`) or module
    names (`blocks.0.attn.qkv`). Unmatched parameters are left untouched. All
    matched shapes are validated before any parameter is modified.
    """
    linear_params: dict[str, Tensor] = {}
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.weight.dim() == 2:
            param_name = f"{module_name}.weight" if module_name else "weight"
            linear_params[param_name] = module.weight

    pending: list[tuple[str, Tensor, Tensor]] = []
    for name, layer in export.layers.items():
        if name in linear_params:
            target = linear_params[name]
        elif f"{name}.weight" in linear_params:
            target = linear_params[f"{name}.weight"]
        else:
            continue
        if tuple(target.shape) != tuple(layer.weight.shape):
            raise ValueError(
                f"shape mismatch for layer {name!r}: model expects {tuple(target.shape)}, "
                f"export provides {tuple(layer.weight.shape)}"
            )
        pending.append((name, target, layer.weight))

    applied: list[str] = []
    with torch.no_grad():
        for name, target, weight in pending:
            target.copy_(weight.to(device=target.device, dtype=target.dtype))
            applied.append(name)
    return applied


def compare_mse_vs_rtn(weight: Tensor, exported_weight: Tensor, bits: int = 4) -> dict[str, float]:
    """Compare reconstruction MSE of `exported_weight` against `scratchgpt.quantize` RTN."""
    if weight.shape != exported_weight.shape:
        raise ValueError(
            f"weight shape {tuple(weight.shape)} does not match exported_weight shape "
            f"{tuple(exported_weight.shape)}"
        )
    reference = weight.detach().float().cpu()
    exported = exported_weight.detach().float().cpu()
    rtn = dequantize_tensor(quantize_tensor(reference, bits=bits, clip_search=False))
    rtn_clip = dequantize_tensor(quantize_tensor(reference, bits=bits, clip_search=True))

    export_mse = float((exported - reference).pow(2).mean().item())
    rtn_mse = float((rtn - reference).pow(2).mean().item())
    rtn_clip_mse = float((rtn_clip - reference).pow(2).mean().item())
    if rtn_mse > 0.0:
        mse_ratio = export_mse / rtn_mse
    elif export_mse == 0.0:
        mse_ratio = 0.0
    else:
        mse_ratio = float("inf")

    return {
        "export_mse": export_mse,
        "rtn_mse": rtn_mse,
        "rtn_clip_mse": rtn_clip_mse,
        "mse_ratio": mse_ratio,
        "delta_mse": export_mse - rtn_mse,
    }
