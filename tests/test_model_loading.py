"""Tests for centralized model registry loading and graceful error handling."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from config.settings import REGISTRY_PATH
from core.model_loader import ModelLoadError, ModelLoader


def test_registry_inventory_counts(model_loader: ModelLoader) -> None:
    primary = model_loader.list_model_ids(role="primary")
    baseline = model_loader.list_model_ids(role="baseline")
    assert len(primary) == 10
    assert len(baseline) == 4
    assert len(model_loader.list_model_ids()) == 14


def test_all_registered_files_present_and_ready(model_loader: ModelLoader) -> None:
    for av in model_loader.get_all_availability(include_baselines=True):
        assert av.status in ("ready", "loaded"), f"{av.model_id} status was {av.status}: {av.message}"
        assert av.size_mb > 0


def test_all_14_models_load_and_verify_schema(model_loader: ModelLoader) -> None:
    for mid in model_loader.list_model_ids():
        info = model_loader.get_model_info(mid)
        model = model_loader.load_model(mid)
        assert hasattr(model, "predict")
        assert int(model.n_features_in_) == info.n_features_in
        assert tuple(str(x) for x in model.feature_names_in_) == info.feature_names_in
        av = model_loader.get_availability(mid)
        assert av.status == "loaded"


def test_unknown_model_id_raises_key_error(model_loader: ModelLoader) -> None:
    with pytest.raises(KeyError):
        model_loader.get_model_info("nonexistent_zos_model")


def test_missing_model_file_handled_gracefully(tmp_path: Path) -> None:
    empty_models = tmp_path / "models"
    empty_models.mkdir()
    loader = ModelLoader(registry_path=REGISTRY_PATH, models_dir=empty_models)
    av = loader.get_availability("temperature")
    assert av.status == "missing"
    with pytest.raises(ModelLoadError, match="missing"):
        loader.load_model("temperature")


def test_empty_model_file_handled_gracefully(tmp_path: Path) -> None:
    bad_models = tmp_path / "models"
    bad_models.mkdir()
    (bad_models / "temperature_model.joblib").write_bytes(b"")
    loader = ModelLoader(registry_path=REGISTRY_PATH, models_dir=bad_models)
    assert loader.get_availability("temperature").status == "corrupted"
    with pytest.raises(ModelLoadError, match="empty"):
        loader.load_model("temperature")


def test_corrupted_model_file_handled_gracefully(tmp_path: Path) -> None:
    bad_models = tmp_path / "models"
    bad_models.mkdir()
    (bad_models / "temperature_model.joblib").write_bytes(b"NOT_A_VALID_JOBLIB_FILE_XYZ123")
    loader = ModelLoader(registry_path=REGISTRY_PATH, models_dir=bad_models)
    with pytest.raises(ModelLoadError, match="Failed to load"):
        loader.load_model("temperature")
    assert loader.get_availability("temperature").status == "corrupted"


def test_corrupted_registry_feature_order_mismatch(tmp_path: Path) -> None:
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    # Reverse feature order intentionally for temperature
    reg["models"]["temperature"]["feature_names_in"] = list(
        reversed(reg["models"]["temperature"]["feature_names_in"])
    )
    bad_reg = tmp_path / "bad_registry.json"
    bad_reg.write_text(json.dumps(reg), encoding="utf-8")
    loader = ModelLoader(registry_path=bad_reg)
    with pytest.raises(ModelLoadError, match="mismatch"):
        loader.load_model("temperature")
