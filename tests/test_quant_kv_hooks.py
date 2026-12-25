"""Tests for optional KV compression hooks and the quant-export/v1 bridge."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from scratchgpt.config import ModelConfig
from scratchgpt.kv_hooks import KVCompressHook, SlidingWindowHook, UniformQuantKVHook
from scratchgpt.model import GPT
from scratchgpt.quant_bridge import (
    SCHEMA_VERSION,
    apply_quant_export_to_model,
    compare_mse_vs_rtn,
    load_quant_export,
)
from scratchgpt.quantize import dequantize_tensor, quantize_tensor


def _make_model(pos: str = "rotary", block_size: int = 24) -> GPT:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=97,
        block_size=block_size,
        n_layer=2,
        n_head=2,
        d_model=32,
        pos=pos,  # type: ignore[arg-type]
    )
    return GPT(config).eval()


def _write_export(
    export_dir: Path,
    manifest: dict[str, Any],
    arrays: dict[str, np.ndarray[Any, Any]],
) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    np.savez(export_dir / "weights.npz", **arrays)
    return export_dir


def test_hooks_implement_protocol() -> None:
    assert isinstance(SlidingWindowHook(window_size=4), KVCompressHook)
    assert isinstance(UniformQuantKVHook(bits=8), KVCompressHook)


@pytest.mark.parametrize("pos", ["rotary", "learned"])
def test_kv_hook_none_is_bit_identical(pos: str) -> None:
    model = _make_model(pos=pos)
    idx = torch.randint(0, 97, (2, 16))

    default_cache = model.new_cache()
    explicit_none_cache = model.new_cache()

    default_prefill = model(idx[:, :6], cache=default_cache)
    explicit_prefill = model(idx[:, :6], cache=explicit_none_cache, kv_hook=None)
    assert torch.equal(default_prefill, explicit_prefill)

    for step in range(6, 16):
        default_step = model(idx[:, step : step + 1], cache=default_cache)
        explicit_step = model(idx[:, step : step + 1], cache=explicit_none_cache, kv_hook=None)
        assert torch.equal(default_step, explicit_step)

    assert default_cache.length == explicit_none_cache.length == 16
    for layer_a, layer_b in zip(default_cache.layers, explicit_none_cache.layers, strict=True):
        assert layer_a is not None and layer_b is not None
        assert torch.equal(layer_a.keys, layer_b.keys)
        assert torch.equal(layer_a.values, layer_b.values)


def test_sliding_window_hook_caps_cache_length_across_decode_steps() -> None:
    model = _make_model(pos="rotary", block_size=24)
    hook = SlidingWindowHook(window_size=4)
    idx = torch.randint(0, 97, (2, 20))
    cache = model.new_cache()

    prefill_logits = model(idx[:, :8], cache=cache, kv_hook=hook)
    assert prefill_logits.shape == (2, 8, 97)
    assert torch.isfinite(prefill_logits).all()
    assert cache.length == 8
    for layer_cache in cache.layers:
        assert layer_cache is not None
        assert layer_cache.keys.shape[2] == 4
        assert layer_cache.values.shape[2] == 4

    for step in range(8, 20):
        step_logits = model(idx[:, step : step + 1], cache=cache, kv_hook=hook)
        assert step_logits.shape == (2, 1, 97)
        assert torch.isfinite(step_logits).all()
        assert cache.length == step + 1
        for layer_cache in cache.layers:
            assert layer_cache is not None
            assert layer_cache.keys.shape[2] == 4
            assert layer_cache.values.shape[2] == 4


def test_sliding_window_hook_multi_token_chunk_after_truncation() -> None:
    model = _make_model(pos="rotary", block_size=24)
    hook = SlidingWindowHook(window_size=3)
    idx = torch.randint(0, 97, (1, 18))
    cache = model.new_cache()

    assert torch.isfinite(model(idx[:, :10], cache=cache, kv_hook=hook)).all()
    assert torch.isfinite(model(idx[:, 10:15], cache=cache, kv_hook=hook)).all()
    assert torch.isfinite(model(idx[:, 15:18], cache=cache, kv_hook=hook)).all()
    assert cache.length == 18
    for layer_cache in cache.layers:
        assert layer_cache is not None
        assert layer_cache.keys.shape[2] == 3


def test_sliding_window_hook_rejects_non_positive_window() -> None:
    with pytest.raises(ValueError, match="window_size"):
        SlidingWindowHook(window_size=0)


@pytest.mark.parametrize("per_channel", [False, True])
def test_uniform_quant_kv_hook_produces_close_finite_logits_at_8bit(per_channel: bool) -> None:
    model = _make_model(pos="rotary", block_size=24)
    idx = torch.randint(0, 97, (2, 16))

    def _run(hook: KVCompressHook | None) -> torch.Tensor:
        cache = model.new_cache()
        outputs = [model(idx[:, :6], cache=cache, kv_hook=hook)]
        outputs.extend(model(idx[:, t : t + 1], cache=cache, kv_hook=hook) for t in range(6, 16))
        return torch.cat(outputs, dim=1)

    fp32_logits = _run(None)
    q8_logits = _run(UniformQuantKVHook(bits=8, per_channel=per_channel))
    q4_logits = _run(UniformQuantKVHook(bits=4, per_channel=per_channel))

    assert torch.isfinite(q8_logits).all()
    assert torch.isfinite(q4_logits).all()
    drift8 = (q8_logits - fp32_logits).abs().max().item()
    drift4 = (q4_logits - fp32_logits).abs().max().item()
    assert drift8 < 0.05
    assert drift8 < drift4


def test_uniform_quant_kv_hook_rejects_invalid_bits() -> None:
    with pytest.raises(ValueError, match="bits"):
        UniformQuantKVHook(bits=1)
    with pytest.raises(ValueError, match="bits"):
        UniformQuantKVHook(bits=16)


def test_load_quant_export_round_trips_float_weights(tmp_path: Path) -> None:
    weight = np.random.default_rng(0).normal(size=(96, 32)).astype(np.float32)
    scale = np.ones((96,), dtype=np.float32) * 0.01
    smooth = np.ones((32,), dtype=np.float32)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "method": "awq",
        "bits": 4,
        "group_size": 32,
        "source_model": "scratchgpt-tiny",
        "layers": [
            {
                "name": "blocks.0.attn.qkv.weight",
                "shape": [96, 32],
                "weight_key": "l0_w",
                "scale_key": "l0_s",
                "smooth_key": "l0_sm",
                "mse": 1.25e-4,
            }
        ],
    }
    export_dir = _write_export(
        tmp_path / "export_float",
        manifest,
        {"l0_w": weight, "l0_s": scale, "l0_sm": smooth},
    )

    export = load_quant_export(export_dir)
    assert export.manifest.schema_version == SCHEMA_VERSION
    assert export.manifest.method == "awq"
    assert export.manifest.bits == 4
    layer = export.layers["blocks.0.attn.qkv.weight"]
    assert torch.allclose(layer.weight, torch.from_numpy(weight))
    assert torch.allclose(layer.scale, torch.from_numpy(scale))
    assert layer.smooth is not None and torch.allclose(layer.smooth, torch.from_numpy(smooth))
    assert layer.zero is None


def test_load_quant_export_dequantizes_integer_weights(tmp_path: Path) -> None:
    codes = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int8)
    scale = np.array([0.5, 0.25], dtype=np.float32)
    zero = np.array([1.0, 4.0], dtype=np.float32)
    expected = (codes.astype(np.float32) - zero[:, None]) * scale[:, None]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "method": "rtn",
        "bits": 4,
        "group_size": 4,
        "source_model": "synthetic",
        "layers": [
            {
                "name": "blocks.0.attn.proj.weight",
                "shape": [2, 4],
                "weight_key": "w",
                "scale_key": "s",
                "zero_key": "z",
                "mse": 0.0,
            }
        ],
    }
    export_dir = _write_export(
        tmp_path / "export_int", manifest, {"w": codes, "s": scale, "z": zero}
    )

    export = load_quant_export(export_dir)
    layer = export.layers["blocks.0.attn.proj.weight"]
    assert torch.allclose(layer.weight, torch.from_numpy(expected))
    assert layer.zero is not None and torch.allclose(layer.zero, torch.from_numpy(zero))


def test_load_quant_export_rejects_bad_schema_shape_and_non_finite(tmp_path: Path) -> None:
    base_layer = {
        "name": "blocks.0.attn.proj.weight",
        "shape": [32, 32],
        "weight_key": "w",
        "scale_key": "s",
        "mse": 0.01,
    }
    bad_schema_dir = _write_export(
        tmp_path / "bad_schema",
        {
            "schema_version": "quant-export/v99",
            "method": "rtn",
            "bits": 4,
            "group_size": 32,
            "source_model": "synthetic",
            "layers": [base_layer],
        },
        {"w": np.zeros((32, 32), dtype=np.float32), "s": np.ones((32,), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="schema_version"):
        load_quant_export(bad_schema_dir)

    bad_shape_dir = _write_export(
        tmp_path / "bad_shape",
        {
            "schema_version": SCHEMA_VERSION,
            "method": "rtn",
            "bits": 4,
            "group_size": 32,
            "source_model": "synthetic",
            "layers": [base_layer],
        },
        {"w": np.zeros((16, 32), dtype=np.float32), "s": np.ones((16,), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="shape"):
        load_quant_export(bad_shape_dir)

    nan_weight = np.zeros((32, 32), dtype=np.float32)
    nan_weight[0, 0] = np.nan
    non_finite_dir = _write_export(
        tmp_path / "non_finite",
        {
            "schema_version": SCHEMA_VERSION,
            "method": "rtn",
            "bits": 4,
            "group_size": 32,
            "source_model": "synthetic",
            "layers": [base_layer],
        },
        {"w": nan_weight, "s": np.ones((32,), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_quant_export(non_finite_dir)

    with pytest.raises(FileNotFoundError, match="manifest"):
        load_quant_export(tmp_path / "does_not_exist")


def test_apply_quant_export_to_model_updates_only_matching_linear_layers(tmp_path: Path) -> None:
    model = _make_model()
    original_qkv = model.blocks[0].attn.qkv.weight.detach().clone()
    original_proj = model.blocks[0].attn.proj.weight.detach().clone()
    original_block1_proj = model.blocks[1].attn.proj.weight.detach().clone()
    original_emb = model.tok_emb.weight.detach().clone()

    new_qkv = (original_qkv * 0.5).numpy().astype(np.float32)
    new_proj = (original_proj + 0.01).numpy().astype(np.float32)
    unmatched = np.zeros((8, 8), dtype=np.float32)

    export_dir = _write_export(
        tmp_path / "apply_export",
        {
            "schema_version": SCHEMA_VERSION,
            "method": "gptq",
            "bits": 4,
            "group_size": 32,
            "source_model": "scratchgpt-tiny",
            "layers": [
                {
                    "name": "blocks.0.attn.qkv.weight",
                    "shape": [96, 32],
                    "weight_key": "qkv_w",
                    "scale_key": "qkv_s",
                    "mse": 0.001,
                },
                {
                    "name": "blocks.0.attn.proj",
                    "shape": [32, 32],
                    "weight_key": "proj_w",
                    "scale_key": "proj_s",
                    "mse": 0.002,
                },
                {
                    "name": "missing.layer.weight",
                    "shape": [8, 8],
                    "weight_key": "miss_w",
                    "scale_key": "miss_s",
                    "mse": 0.0,
                },
            ],
        },
        {
            "qkv_w": new_qkv,
            "qkv_s": np.ones((96,), dtype=np.float32),
            "proj_w": new_proj,
            "proj_s": np.ones((32,), dtype=np.float32),
            "miss_w": unmatched,
            "miss_s": np.ones((8,), dtype=np.float32),
        },
    )

    applied = apply_quant_export_to_model(model, load_quant_export(export_dir))
    assert applied == ["blocks.0.attn.qkv.weight", "blocks.0.attn.proj"]
    assert torch.allclose(model.blocks[0].attn.qkv.weight, torch.from_numpy(new_qkv))
    assert torch.allclose(model.blocks[0].attn.proj.weight, torch.from_numpy(new_proj))
    assert torch.equal(model.blocks[1].attn.proj.weight, original_block1_proj)
    assert torch.equal(model.tok_emb.weight, original_emb)


def test_apply_quant_export_is_atomic_on_shape_mismatch(tmp_path: Path) -> None:
    model = _make_model()
    original_qkv = model.blocks[0].attn.qkv.weight.detach().clone()
    export_dir = _write_export(
        tmp_path / "mismatch_export",
        {
            "schema_version": SCHEMA_VERSION,
            "method": "rtn",
            "bits": 4,
            "group_size": 32,
            "source_model": "synthetic",
            "layers": [
                {
                    "name": "blocks.0.attn.qkv.weight",
                    "shape": [96, 32],
                    "weight_key": "qkv_w",
                    "scale_key": "qkv_s",
                    "mse": 0.0,
                },
                {
                    "name": "blocks.0.attn.proj.weight",
                    "shape": [16, 16],
                    "weight_key": "proj_w",
                    "scale_key": "proj_s",
                    "mse": 0.0,
                },
            ],
        },
        {
            "qkv_w": np.zeros((96, 32), dtype=np.float32),
            "qkv_s": np.ones((96,), dtype=np.float32),
            "proj_w": np.zeros((16, 16), dtype=np.float32),
            "proj_s": np.ones((16,), dtype=np.float32),
        },
    )

    with pytest.raises(ValueError, match="shape mismatch"):
        apply_quant_export_to_model(model, load_quant_export(export_dir))
    assert torch.equal(model.blocks[0].attn.qkv.weight, original_qkv)


def test_compare_mse_vs_rtn() -> None:
    torch.manual_seed(0)
    weight = torch.randn(32, 64)
    rtn_restored = dequantize_tensor(quantize_tensor(weight, bits=4, clip_search=False))
    metrics = compare_mse_vs_rtn(weight, rtn_restored, bits=4)

    assert metrics["export_mse"] == pytest.approx(metrics["rtn_mse"], rel=1e-6, abs=1e-9)
    assert metrics["mse_ratio"] == pytest.approx(1.0, rel=1e-5)
    assert metrics["delta_mse"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["rtn_clip_mse"] <= metrics["rtn_mse"] + 1e-9

    with pytest.raises(ValueError, match="does not match"):
        compare_mse_vs_rtn(weight, weight[:16], bits=4)
