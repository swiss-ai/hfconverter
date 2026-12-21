"""Unit tests for Apertus2 0.1-0.4 config contract and export-key validation."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import check_apertus2_export_keys

REPO_ROOT = Path(__file__).resolve().parents[1]
CHONK_REF = REPO_ROOT / "examples" / "apertus2-chonk-hf-reference"
MEGACHONK_REF = REPO_ROOT / "examples" / "apertus2-megachonk-hf-reference"


def _load_apertus2_config_class():
    try:
        import huggingface_hub.dataclasses  # noqa: F401
        import transformers.configuration_utils  # noqa: F401
    except ImportError:
        return None
    spec = importlib.util.spec_from_file_location(
        "apertus2_test_configuration", CHONK_REF / "configuration_apertus2.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Apertus2Config


class ReferenceConfigSchemaTests(unittest.TestCase):
    def test_reference_configs_declare_expected_versions(self) -> None:
        chonk = json.loads((CHONK_REF / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(chonk["apertus2_architecture_version"], "0.1")
        self.assertIs(chonk["linear_attn_output_gate_bias"], True)
        self.assertIs(chonk["linear_attn_a_log_per_channel"], False)
        self.assertIs(chonk["embedding_norm"], False)
        self.assertIs(chonk["residual_gate"], False)
        self.assertIsNone(chonk["residual_gate_temperature"])
        self.assertIsNone(chonk["residual_gate_eps"])

        megachonk = json.loads(
            (MEGACHONK_REF / "config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(megachonk["apertus2_architecture_version"], "0.2")
        self.assertIs(megachonk["linear_attn_output_gate_bias"], False)
        self.assertIs(megachonk["linear_attn_a_log_per_channel"], True)
        self.assertIs(megachonk["embedding_norm"], False)
        self.assertIs(megachonk["residual_gate"], False)
        self.assertIsNone(megachonk["residual_gate_temperature"])
        self.assertIsNone(megachonk["residual_gate_eps"])


class ExportKeyCheckTests(unittest.TestCase):
    def test_expected_hf_keys_includes_v03_and_v04_explicit_tensors(self) -> None:
        mappings = [
            SimpleNamespace(hf_param="model.embed_tokens.weight"),
            SimpleNamespace(hf_param="model.embed_norm.weight"),
            SimpleNamespace(hf_param="model.norm.weight"),
            SimpleNamespace(hf_param="model.norm_pre_affine.weight"),
            SimpleNamespace(hf_param="model.layers.0.attention_pre_affine.weight"),
            SimpleNamespace(hf_param="model.layers.0.feedforward_pre_affine.weight"),
            SimpleNamespace(
                hf_param="model.layers.0.post_attention_residual_gate.gate"
            ),
            SimpleNamespace(
                hf_param="model.layers.0.post_feedforward_residual_gate.gate"
            ),
            SimpleNamespace(
                hf_param={
                    "gate": "model.layers.0.mlp.experts.*.gate_proj.weight",
                    "up": "model.layers.0.mlp.experts.*.up_proj.weight",
                }
            ),
        ]
        bridge = SimpleNamespace(
            hf_pretrained=SimpleNamespace(n_routed_experts=2),
            _model_bridge=SimpleNamespace(
                mapping_registry=lambda: SimpleNamespace(mappings=mappings)
            ),
        )

        keys = check_apertus2_export_keys._expected_hf_keys(bridge)

        self.assertIn("model.embed_norm.weight", keys)
        self.assertIn("model.norm_pre_affine.weight", keys)
        self.assertIn("model.layers.0.attention_pre_affine.weight", keys)
        self.assertIn("model.layers.0.feedforward_pre_affine.weight", keys)
        self.assertIn("model.layers.0.post_attention_residual_gate.gate", keys)
        self.assertIn("model.layers.0.post_feedforward_residual_gate.gate", keys)
        self.assertIn("model.layers.0.mlp.experts.0.gate_proj.weight", keys)
        self.assertIn("model.layers.0.mlp.experts.1.up_proj.weight", keys)

    def test_tracked_apertus2_mcore_patches_present(self) -> None:
        patch_dir = REPO_ROOT / "patches" / "apertus2"
        expected = [
            "0001-embedding-norm-and-residual-gate.patch",
            "0002-marin-exact-qb-config.patch",
        ]
        self.assertEqual(sorted(p.name for p in patch_dir.glob("*.patch")), expected)
        for name in expected:
            self.assertGreater((patch_dir / name).stat().st_size, 0)


class Apertus2ConfigValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config_cls = _load_apertus2_config_class()
        if self.config_cls is None:
            self.skipTest("requires transformers and huggingface_hub")

    def _base_megachonk(self, **overrides):
        data = json.loads((MEGACHONK_REF / "config.json").read_text(encoding="utf-8"))
        data.update(overrides)
        return self.config_cls(**data)

    def test_loads_chonk_v01_and_megachonk_v02_to_v04(self) -> None:
        chonk_data = json.loads((CHONK_REF / "config.json").read_text(encoding="utf-8"))
        chonk = self.config_cls(**chonk_data)
        self.assertEqual(chonk.apertus2_architecture_version, "0.1")
        self.assertFalse(chonk.embedding_norm)
        self.assertFalse(chonk.residual_gate)

        v02 = self._base_megachonk(moe_router_quantile_balancing_method="marin_exact")
        self.assertEqual(v02.apertus2_architecture_version, "0.2")
        self.assertEqual(v02.moe_router_quantile_balancing_method, "legacy")

        v03 = self._base_megachonk(
            apertus2_architecture_version="0.3",
            embedding_norm=True,
        )
        self.assertEqual(v03.apertus2_architecture_version, "0.3")
        self.assertTrue(v03.embedding_norm)
        self.assertFalse(v03.residual_gate)

        v04 = self._base_megachonk(
            apertus2_architecture_version="0.4",
            embedding_norm=True,
            residual_gate=True,
            residual_gate_temperature=0.3,
            residual_gate_eps=1e-3,
            residual_multiplier=1.0,
        )
        self.assertEqual(v04.apertus2_architecture_version, "0.4")
        self.assertTrue(v04.embedding_norm)
        self.assertTrue(v04.residual_gate)
        self.assertAlmostEqual(v04.residual_gate_temperature, 0.3)
        self.assertAlmostEqual(v04.residual_gate_eps, 1e-3)

    def test_rejects_mismatched_version_and_flags(self) -> None:
        bad_cases = [
            {"apertus2_architecture_version": "0.5"},
            {"apertus2_architecture_version": "0.1", "linear_attn_a_log_per_channel": True},
            {"apertus2_architecture_version": "0.2", "embedding_norm": True},
            {"apertus2_architecture_version": "0.3", "embedding_norm": False},
            {"apertus2_architecture_version": "0.4", "residual_gate": False},
            {
                "apertus2_architecture_version": "0.4",
                "residual_gate": True,
                "sandwich_norm": False,
            },
            {
                "apertus2_architecture_version": "0.4",
                "residual_gate": True,
                "residual_gate_temperature": 0.0,
            },
            {
                "apertus2_architecture_version": "0.2",
                "residual_gate": False,
                "residual_gate_temperature": 0.3,
            },
        ]
        for overrides in bad_cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self._base_megachonk(**overrides)


if __name__ == "__main__":
    unittest.main()
