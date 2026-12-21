"""Shared pytest fixtures for NeelDrishti."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.model_loader import ModelLoader
from core.prediction_service import PredictionService


@pytest.fixture(scope="session")
def model_loader() -> ModelLoader:
    return ModelLoader(use_mmap=True)


@pytest.fixture(scope="session")
def prediction_service(model_loader: ModelLoader) -> PredictionService:
    return PredictionService(loader=model_loader)
