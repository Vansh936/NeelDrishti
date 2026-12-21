"""Centralized, fault-tolerant model registry and lazy joblib loader."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

from config.settings import MODELS_DIR, REGISTRY_PATH


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be loaded or fails structural checks."""


@dataclass(frozen=True)
class ModelInfo:
    """Verified metadata for a single registered model."""

    id: str
    display_name: str
    short_name: str
    variable: str
    category: str
    role: str
    filename: str
    unit: str
    description: str
    estimator_class: str
    n_features_in: int
    feature_names_in: tuple[str, ...]
    n_outputs: int
    training_samples_count: int | None
    file_size_mb: float
    sha256: str | None
    mmap_supported: bool
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    feature_split_bounds: dict[str, dict[str, Any]] = field(default_factory=dict)
    feature_importances: dict[str, float] = field(default_factory=dict)
    leaf_value_stats: dict[str, Any] = field(default_factory=dict)
    unit_verified_note: str = ""
    evaluation_metrics: dict[str, float] | None = None
    evaluation_metrics_note: str = ""
    paired_baseline: str | None = None
    paired_primary: str | None = None
    verified: bool = False
    verification_checks: dict[str, Any] = field(default_factory=dict)

    @property
    def file_path(self) -> Path:
        return MODELS_DIR / self.filename

    @property
    def required_environmental_features(self) -> tuple[str, ...]:
        """Features beyond spatiotemporal/bathymetric and derived current components."""
        base = {"latitude", "longitude", "depth", "day_of_year", "month", "season", "elevation"}
        derived = {"current_magnitude", "current_direction"}
        return tuple(f for f in self.feature_names_in if f not in base and f not in derived)

    @property
    def requires_derived_current(self) -> bool:
        return "current_magnitude" in self.feature_names_in or "current_direction" in self.feature_names_in


@dataclass
class ModelAvailability:
    """Runtime availability status for a registered model."""

    model_id: str
    display_name: str
    filename: str
    category: str
    role: str
    status: str  # "ready", "loaded", "missing", "corrupted"
    message: str
    size_mb: float


class ModelLoader:
    """Centralized, lazy model loader backed by config/model_registry.json."""

    def __init__(
        self,
        registry_path: Path | None = None,
        models_dir: Path | None = None,
        use_mmap: bool = True,
    ) -> None:
        self.registry_path = Path(registry_path) if registry_path else REGISTRY_PATH
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
        self.use_mmap = use_mmap
        self._registry_raw: dict[str, Any] = {}
        self._models_info: dict[str, ModelInfo] = {}
        self._loaded_models: dict[str, Any] = {}
        self._load_errors: dict[str, str] = {}
        self._load_times_sec: dict[str, float] = {}
        self._load_registry()

    def _load_registry(self) -> None:
        if not self.registry_path.exists():
            raise FileNotFoundError(f"Model registry not found: {self.registry_path}")
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self._registry_raw = raw
        models_section = raw.get("models", {})
        parsed: dict[str, ModelInfo] = {}
        for model_id, entry in models_section.items():
            parsed[model_id] = ModelInfo(
                id=entry["id"],
                display_name=entry["display_name"],
                short_name=entry["short_name"],
                variable=entry["variable"],
                category=entry["category"],
                role=entry.get("role", "primary"),
                filename=entry["filename"],
                unit=entry["unit"],
                description=entry.get("description", ""),
                estimator_class=entry["estimator_class"],
                n_features_in=int(entry["n_features_in"]),
                feature_names_in=tuple(entry["feature_names_in"]),
                n_outputs=int(entry.get("n_outputs", 1)),
                training_samples_count=entry.get("training_samples_count"),
                file_size_mb=float(entry.get("file_size_mb", 0.0)),
                sha256=entry.get("sha256"),
                mmap_supported=bool(entry.get("mmap_supported", False)),
                hyperparameters=dict(entry.get("hyperparameters", {})),
                feature_split_bounds=dict(entry.get("feature_split_bounds", {})),
                feature_importances=dict(entry.get("feature_importances", {})),
                leaf_value_stats=dict(entry.get("leaf_value_stats", {})),
                unit_verified_note=entry.get("unit_verified_note", ""),
                evaluation_metrics=entry.get("evaluation_metrics"),
                evaluation_metrics_note=entry.get("evaluation_metrics_note", ""),
                paired_baseline=entry.get("paired_baseline"),
                paired_primary=entry.get("paired_primary"),
                verified=bool(entry.get("verified", False)),
                verification_checks=dict(entry.get("verification_checks", {})),
            )
        self._models_info = parsed

    @property
    def registry_metadata(self) -> dict[str, Any]:
        return {k: v for k, v in self._registry_raw.items() if k != "models"}

    def list_model_ids(
        self,
        *,
        role: str | None = None,
        category: str | None = None,
    ) -> list[str]:
        ids: list[str] = []
        for mid, info in self._models_info.items():
            if role and info.role != role:
                continue
            if category and info.category != category:
                continue
            ids.append(mid)
        return ids

    def get_model_info(self, model_id: str) -> ModelInfo:
        if model_id not in self._models_info:
            raise KeyError(f"Unknown model_id: {model_id!r}")
        return self._models_info[model_id]

    def get_model_path(self, model_id: str) -> Path:
        info = self.get_model_info(model_id)
        return self.models_dir / info.filename

    def is_file_present(self, model_id: str) -> bool:
        try:
            p = self.get_model_path(model_id)
            return p.is_file() and p.stat().st_size > 0
        except KeyError:
            return False

    def load_model(self, model_id: str, *, force_reload: bool = False) -> Any:
        """Load a verified model independently and cache it in memory."""
        info = self.get_model_info(model_id)
        if not force_reload and model_id in self._loaded_models:
            return self._loaded_models[model_id]

        model_path = self.get_model_path(model_id)
        if not model_path.exists():
            msg = f"Model file missing: {model_path}"
            self._load_errors[model_id] = msg
            raise ModelLoadError(msg)

        if model_path.stat().st_size == 0:
            msg = f"Model file is empty (0 bytes): {model_path}"
            self._load_errors[model_id] = msg
            raise ModelLoadError(msg)

        t0 = time.perf_counter()
        try:
            mmap_mode = "r" if (self.use_mmap and info.mmap_supported) else None
            try:
                model = joblib.load(model_path, mmap_mode=mmap_mode)
            except (ValueError, OSError, TypeError):
                if mmap_mode is not None:
                    model = joblib.load(model_path, mmap_mode=None)
                else:
                    raise
        except Exception as exc:
            msg = f"Failed to load model '{model_id}' ({model_path.name}): {exc}"
            self._load_errors[model_id] = msg
            raise ModelLoadError(msg) from exc

        # Structural verification against registry
        if not hasattr(model, "predict"):
            msg = f"Loaded object for '{model_id}' does not expose a .predict() method."
            self._load_errors[model_id] = msg
            raise ModelLoadError(msg)

        actual_n_features = getattr(model, "n_features_in_", None)
        if actual_n_features is not None and int(actual_n_features) != info.n_features_in:
            msg = (
                f"Feature count mismatch for '{model_id}': "
                f"registry expects {info.n_features_in}, model has {actual_n_features}."
            )
            self._load_errors[model_id] = msg
            raise ModelLoadError(msg)

        if hasattr(model, "feature_names_in_"):
            actual_names = tuple(str(x) for x in model.feature_names_in_)
            if actual_names != info.feature_names_in:
                msg = (
                    f"Feature order/name mismatch for '{model_id}': "
                    f"registry expects {info.feature_names_in}, model has {actual_names}."
                )
                self._load_errors[model_id] = msg
                raise ModelLoadError(msg)

        elapsed = time.perf_counter() - t0
        self._loaded_models[model_id] = model
        self._load_times_sec[model_id] = elapsed
        self._load_errors.pop(model_id, None)
        return model

    def get_load_time(self, model_id: str) -> float | None:
        return self._load_times_sec.get(model_id)

    def get_last_error(self, model_id: str) -> str | None:
        return self._load_errors.get(model_id)

    def get_availability(self, model_id: str) -> ModelAvailability:
        info = self.get_model_info(model_id)
        path = self.get_model_path(model_id)
        if model_id in self._loaded_models:
            dt = self._load_times_sec.get(model_id, 0.0)
            return ModelAvailability(
                model_id=model_id,
                display_name=info.display_name,
                filename=info.filename,
                category=info.category,
                role=info.role,
                status="loaded",
                message=f"Loaded in {dt:.2f}s (mmap={'on' if (self.use_mmap and info.mmap_supported) else 'off'})",
                size_mb=info.file_size_mb,
            )
        if not path.exists():
            return ModelAvailability(
                model_id=model_id,
                display_name=info.display_name,
                filename=info.filename,
                category=info.category,
                role=info.role,
                status="missing",
                message=f"File not found at {path.name}",
                size_mb=info.file_size_mb,
            )
        if path.stat().st_size == 0:
            return ModelAvailability(
                model_id=model_id,
                display_name=info.display_name,
                filename=info.filename,
                category=info.category,
                role=info.role,
                status="corrupted",
                message="File is empty (0 bytes)",
                size_mb=0.0,
            )
        if model_id in self._load_errors:
            return ModelAvailability(
                model_id=model_id,
                display_name=info.display_name,
                filename=info.filename,
                category=info.category,
                role=info.role,
                status="corrupted",
                message=self._load_errors[model_id],
                size_mb=round(path.stat().st_size / 1048576, 2),
            )
        return ModelAvailability(
            model_id=model_id,
            display_name=info.display_name,
            filename=info.filename,
            category=info.category,
            role=info.role,
            status="ready",
            message="File verified on disk (lazy-loaded on demand)",
            size_mb=round(path.stat().st_size / 1048576, 2),
        )

    def get_all_availability(self, *, include_baselines: bool = True) -> list[ModelAvailability]:
        role = None if include_baselines else "primary"
        return [self.get_availability(mid) for mid in self.list_model_ids(role=role)]

    def unload_model(self, model_id: str) -> None:
        self._loaded_models.pop(model_id, None)

    def clear_cache(self) -> None:
        self._loaded_models.clear()
