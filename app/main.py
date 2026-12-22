from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.engine import analyze_batch, analyze_review

# Create the FastAPI app (this also auto-generates Swagger UI at /docs)
app = FastAPI(
    title="Aspect-Based Sentiment & Review Classification API",
    description="Extracts product aspects (Material, Quality, Value), star ratings, and tags from reviews.",
    version="1.0.0",
)


# --- Input Schemas (Pydantic validates incoming JSON automatically) ---
class ReviewRequest(BaseModel):
    review_text: str = Field(..., min_length=3, description="Raw customer review text")


class BatchReviewRequest(BaseModel):
    reviews: list[str] = Field(..., min_length=1, max_length=64, description="List of reviews to analyze")


# --- API Endpoints ---
@app.get("/health")
def health_check():
    """Simple check to confirm the API is running."""
    return {"status": "ok"}


@app.post("/analyze")
def analyze_single_review(payload: ReviewRequest):
    """Analyze a single customer review."""
    try:
        result = analyze_review(payload.review_text)
        return {
            "input_review": payload.review_text,
            "result": result,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/batch")
def analyze_multiple_reviews(payload: BatchReviewRequest):
    """Analyze a batch of reviews (up to 64) in one request."""
    try:
        results = analyze_batch(payload.reviews)
        return {
            "count": len(results),
            "results": results,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))