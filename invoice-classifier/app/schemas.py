"""
schemas.py - Pydantic models for FastAPI request & response validation.
"""

from pydantic import BaseModel, field_validator


class PredictRequest(BaseModel):
    """Schema for the POST /predict request body."""

    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("text field must not be empty or whitespace only")
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"text": "AWS monthly cloud hosting bill"},
                {"text": "Blue Dart courier charges for warehouse delivery"},
            ]
        }
    }


class PredictResponse(BaseModel):
    """Schema for the POST /predict response body."""

    category: str
    confidence: float

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"category": "Cloud/Software", "confidence": 0.97},
                {"category": "Logistics", "confidence": 0.93},
            ]
        }
    }


class HealthResponse(BaseModel):
    """Schema for the GET /health response body."""

    status: str
    model_loaded: bool
