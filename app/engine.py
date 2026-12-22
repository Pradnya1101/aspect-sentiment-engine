import time
import torch
from transformers import pipeline

# Check if your Mac has Apple Silicon GPU (MPS), otherwise use CPU
DEVICE = 0 if torch.backends.mps.is_available() else -1

# Load the pre-trained model once when the app starts (not inside the function!)
# Loading it globally keeps every API request fast.
classifier = pipeline(
    task="sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    device=DEVICE,
)

# Keywords to detect which product aspect the customer is talking about
ASPECT_KEYWORDS = {
    "material": ["material", "fabric", "cloth", "cotton", "polyester", "texture", "silk"],
    "quality": ["quality", "durable", "stitching", "zipper", "torn", "broke", "flimsy", "sturdy"],
    "value": ["worth", "price", "expensive", "cheap", "cost", "value", "overpriced", "money"],
}

# Tags we assign based on aspect + positive/negative sentiment
ASPECT_TAGS = {
    "material": ("Premium Material", "Poor Material Quality"),
    "quality": ("Durable / High Quality", "Low Durability / Defective"),
    "value": ("Value for Money", "Overpriced / Not Worth"),
}


def get_aspect_tags(text_lower: str, is_positive: bool) -> list[str]:
    """Find which aspects are mentioned in the review and assign matching tags."""
    tags = []

    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(word in text_lower for word in keywords):
            positive_tag, negative_tag = ASPECT_TAGS[aspect]
            tags.append(positive_tag if is_positive else negative_tag)

    # If no specific keyword matched, add a general tag
    if not tags:
        tags.append("Generally Recommended" if is_positive else "Customer Dissatisfied")

    return tags


def calculate_stars(is_positive: bool, confidence: float) -> int:
    """Turn sentiment label + model confidence into a simple 1-to-5 star rating."""
    if is_positive:
        return 5 if confidence >= 0.90 else 4
    return 1 if confidence >= 0.85 else 2


def analyze_review(review_text: str) -> dict:
    """Analyze a single product review and return stars, tags, and latency."""
    start_time = time.perf_counter()

    # Run the pre-trained DistilBERT model on the text
    prediction = classifier(review_text)[0]
    label = prediction["label"]
    confidence = float(prediction["score"])
    is_positive = label == "POSITIVE"

    # Build aspect tags and star rating using our helper functions
    tags = get_aspect_tags(review_text.lower(), is_positive)
    stars = calculate_stars(is_positive, confidence)

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "calculated_stars": stars,
        "recommendation_tags": tags,
        "sentiment_label": label,
        "sentiment_confidence": round(confidence, 4),
        "latency_ms": latency_ms,
    }


def analyze_batch(reviews: list[str]) -> list[dict]:
    """Analyze multiple reviews at once (faster than looping one by one)."""
    start_time = time.perf_counter()

    # Pass the whole list to the pipeline so PyTorch batches it efficiently
    predictions = classifier(reviews, batch_size=16)
    total_ms = (time.perf_counter() - start_time) * 1000
    avg_latency_ms = round(total_ms / max(len(reviews), 1), 2)

    results = []
    for text, pred in zip(reviews, predictions):
        label = pred["label"]
        confidence = float(pred["score"])
        is_positive = label == "POSITIVE"

        results.append({
            "input_review": text,
            "calculated_stars": calculate_stars(is_positive, confidence),
            "recommendation_tags": get_aspect_tags(text.lower(), is_positive),
            "sentiment_label": label,
            "sentiment_confidence": round(confidence, 4),
            "avg_latency_ms": avg_latency_ms,
        })

    return results


# Quick local test when you run: python app/engine.py
if __name__ == "__main__":
    sample_reviews = [
        "The cotton material is breathable and soft, but the zipper broke on day two.",
        "Completely overpriced for such flimsy fabric, total waste of money.",
        "Incredible stitching quality and durable fit, worth every single cent!",
    ]

    for review in sample_reviews:
        output = analyze_review(review)
        print(f"\nReview : {review}")
        print(f"Stars  : {output['calculated_stars']}/5")
        print(f"Tags   : {output['recommendation_tags']}")
        print(f"Score  : {output['sentiment_confidence']} ({output['sentiment_label']})")
        print(f"Latency: {output['latency_ms']} ms")