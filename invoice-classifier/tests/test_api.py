"""
test_api.py - Pytest test suite for the Invoice Expense Classifier API.

Run tests
---------
    # From the project root (models/ must exist — run train.py first):
    pytest tests/test_api.py -v

Requires
--------
    pip install pytest httpx
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# Ensure the project root is on sys.path so that `from app.main import app` works
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import app
from app import model_loader


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """
    Create a TestClient with the model loaded.
    If the .pkl files are missing, the model_loader.is_loaded() will return False
    and /predict will return 503, which we test explicitly.
    """
    # Try to load the real model; silently pass if artefacts don't exist yet
    try:
        model_loader.load_model()
    except model_loader.ModelNotLoadedError:
        pass  # Tests that need the model will be skipped or hit 503

    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_schema(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert "model_loaded" in data
        assert data["status"] == "ok"


# ---------------------------------------------------------------------------
# Predict endpoint — valid inputs
# ---------------------------------------------------------------------------

class TestPredictValid:
    VALID_CATEGORIES = {
        "Logistics",
        "Office Supplies",
        "Cloud/Software",
        "Utilities",
        "Travel",
        "Inventory",
    }

    @pytest.mark.skipif(
        not model_loader.is_loaded(),
        reason="Model artefacts not found — run training/train.py first",
    )
    def test_predict_returns_200(self, client):
        response = client.post("/predict", json={"text": "AWS monthly cloud hosting bill"})
        assert response.status_code == 200

    @pytest.mark.skipif(
        not model_loader.is_loaded(),
        reason="Model artefacts not found — run training/train.py first",
    )
    def test_predict_response_schema(self, client):
        response = client.post("/predict", json={"text": "AWS monthly cloud hosting bill"})
        data = response.json()
        assert "category" in data
        assert "confidence" in data

    @pytest.mark.skipif(
        not model_loader.is_loaded(),
        reason="Model artefacts not found — run training/train.py first",
    )
    def test_predict_category_in_valid_set(self, client):
        response = client.post("/predict", json={"text": "Blue Dart courier delivery charges"})
        data = response.json()
        assert data["category"] in self.VALID_CATEGORIES

    @pytest.mark.skipif(
        not model_loader.is_loaded(),
        reason="Model artefacts not found — run training/train.py first",
    )
    def test_predict_confidence_between_0_and_1(self, client):
        response = client.post("/predict", json={"text": "monthly electricity bill office"})
        data = response.json()
        assert 0.0 <= data["confidence"] <= 1.0

    @pytest.mark.skipif(
        not model_loader.is_loaded(),
        reason="Model artefacts not found — run training/train.py first",
    )
    @pytest.mark.parametrize("text,expected_category", [
        ("AWS monthly cloud hosting bill", "Cloud/Software"),
        ("Blue Dart courier charges for warehouse delivery", "Logistics"),
        ("monthly electricity bill office", "Utilities"),
        ("flight tickets Mumbai to Delhi", "Travel"),
        ("printer paper and stationery items", "Office Supplies"),
        ("raw material purchase from supplier", "Inventory"),
    ])
    def test_predict_known_examples(self, client, text, expected_category):
        response = client.post("/predict", json={"text": text})
        assert response.status_code == 200
        data = response.json()
        assert data["category"] == expected_category, (
            f"Expected '{expected_category}', got '{data['category']}' for text: {text!r}"
        )


# ---------------------------------------------------------------------------
# Predict endpoint — invalid / edge-case inputs
# ---------------------------------------------------------------------------

class TestPredictInvalidInput:
    def test_empty_string_returns_422(self, client):
        response = client.post("/predict", json={"text": ""})
        assert response.status_code == 422

    def test_whitespace_only_returns_422(self, client):
        response = client.post("/predict", json={"text": "   "})
        assert response.status_code == 422

    def test_missing_text_field_returns_422(self, client):
        response = client.post("/predict", json={})
        assert response.status_code == 422

    def test_invalid_json_returns_422(self, client):
        response = client.post(
            "/predict",
            content="not-json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422

    def test_wrong_field_name_returns_422(self, client):
        response = client.post("/predict", json={"invoice": "something"})
        assert response.status_code == 422

    def test_null_text_returns_422(self, client):
        response = client.post("/predict", json={"text": None})
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Model-not-loaded scenario
# ---------------------------------------------------------------------------

class TestModelNotLoaded:
    def test_predict_returns_503_when_model_missing(self, client):
        """Simulate the model being unavailable."""
        with patch.object(model_loader, "_model", None), \
             patch.object(model_loader, "_vectorizer", None):
            response = client.post(
                "/predict", json={"text": "some invoice text"}
            )
        assert response.status_code == 503

    def test_503_error_message_is_descriptive(self, client):
        with patch.object(model_loader, "_model", None), \
             patch.object(model_loader, "_vectorizer", None):
            response = client.post(
                "/predict", json={"text": "some invoice text"}
            )
        assert "model" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Root redirect
# ---------------------------------------------------------------------------

class TestRoot:
    def test_root_redirects_to_docs(self, client):
        response = client.get("/", follow_redirects=False)
        assert response.status_code in (301, 302, 307, 308)
        assert response.headers["location"] == "/docs"
