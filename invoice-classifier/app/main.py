"""
main.py - FastAPI application entry point.

Endpoints
---------
GET  /          - Redirect to /docs
GET  /health    - Service health check
POST /predict   - Classify an invoice/expense text string
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import RedirectResponse

from app.model_loader import ModelNotLoadedError, is_loaded, load_model, predict
from app.preprocess import clean_text
from app.schemas import HealthResponse, PredictRequest, PredictResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — load model artefacts once at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model when the server starts; release on shutdown."""
    logger.info("Loading ML model artefacts …")
    try:
        load_model()
        logger.info("Model ready.")
    except ModelNotLoadedError as exc:
        # Log the error but don't crash — /health will report model_loaded=False
        logger.error("Failed to load model: %s", exc)
    yield
    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Invoice Expense Classifier API",
    description=(
        "Classifies invoice or expense text into one of six categories: "
        "**Logistics**, **Office Supplies**, **Cloud/Software**, "
        "**Utilities**, **Travel**, **Inventory**.\n\n"
        "Built with FastAPI + scikit-learn (TF-IDF + Logistic Regression)."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root():
    """Redirect root URL to interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Monitoring"],
)
async def health_check():
    """
    Returns the current health status of the service and whether
    the ML model has been loaded successfully.
    """
    return HealthResponse(
        status="ok",
        model_loaded=is_loaded(),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Classify an invoice/expense text",
    tags=["Prediction"],
    responses={
        200: {"description": "Prediction successful"},
        422: {"description": "Validation error — empty or malformed input"},
        503: {"description": "Model not loaded"},
    },
)
async def predict_category(request: PredictRequest) -> PredictResponse:
    """
    Classify the given **text** into one of the supported expense categories.

    ### Supported Categories
    - `Logistics`
    - `Office Supplies`
    - `Cloud/Software`
    - `Utilities`
    - `Travel`
    - `Inventory`

    ### Example Request
    ```json
    { "text": "AWS monthly cloud hosting bill" }
    ```

    ### Example Response
    ```json
    { "category": "Cloud/Software", "confidence": 0.97 }
    ```
    """
    if not is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "ML model is not available. "
                "Please run `python training/train.py` and restart the server."
            ),
        )

    # Preprocess
    cleaned = clean_text(request.text)

    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Text contains no usable content after preprocessing.",
        )

    # Predict
    category, confidence = predict(cleaned)

    logger.info(
        "Prediction | input=%r | category=%s | confidence=%.4f",
        request.text,
        category,
        confidence,
    )

    return PredictResponse(category=category, confidence=confidence)
