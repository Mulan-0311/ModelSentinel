"""Generate synthetic, non-sensitive demo data for both task types.

Run:  python -m sample_data.generate_sample_data
Output: sample_data/classification/*.csv and sample_data/regression/*.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 42
N_ROWS = 300

CLASSES = ["negative", "neutral", "positive"]
CHANNELS = ["email", "chat", "web_form"]
SEGMENTS = ["tier_1", "tier_2", "tier_3"]


def _predictions(rng: np.random.Generator, truth: np.ndarray, accuracy_by_class: dict[str, float]) -> np.ndarray:
    """Return predictions where each class is correct with its given probability."""
    preds = truth.copy()
    for i, label in enumerate(truth):
        if rng.random() >= accuracy_by_class[label]:
            others = [c for c in CLASSES if c != label]
            preds[i] = rng.choice(others)
    return preds


def generate_classification() -> None:
    out = ROOT / "classification"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    truth = rng.choice(CLASSES, size=N_ROWS, p=[0.3, 0.4, 0.3])
    channels = rng.choice(CHANNELS, size=N_ROWS)
    row_ids = [f"cls_{i + 1:04d}" for i in range(N_ROWS)]

    pd.DataFrame({"row_id": row_ids, "target": truth, "channel": channels}).to_csv(
        out / "evaluation_data.csv", index=False
    )

    # Baseline is a solid model. The regressed candidate handles "neutral" badly.
    baseline = _predictions(rng, truth, {"negative": 0.96, "neutral": 0.90, "positive": 0.95})
    regressed = _predictions(rng, truth, {"negative": 0.76, "neutral": 0.62, "positive": 0.80})
    improved = _predictions(rng, truth, {"negative": 0.98, "neutral": 0.95, "positive": 0.98})

    for name, preds in (
        ("baseline_predictions.csv", baseline),
        ("candidate_regressed_predictions.csv", regressed),
        ("candidate_improved_predictions.csv", improved),
    ):
        pd.DataFrame({"row_id": row_ids, "prediction": preds}).to_csv(out / name, index=False)


def generate_regression() -> None:
    out = ROOT / "regression"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1)

    area = rng.integers(600, 3500, size=N_ROWS)  # square feet
    bedrooms = rng.integers(1, 6, size=N_ROWS)
    tier = rng.choice(SEGMENTS, size=N_ROWS, p=[0.2, 0.5, 0.3])
    base_price = 20000.0 + 140.0 * area + 8000.0 * bedrooms
    noise_sd = 18000.0

    true_price = base_price + rng.normal(0, noise_sd, size=N_ROWS)
    true_price = np.round(np.clip(true_price, 25000, None), 2)

    row_ids = [f"reg_{i + 1:04d}" for i in range(N_ROWS)]
    pd.DataFrame({"row_id": row_ids, "target": true_price, "segment": tier}).to_csv(
        out / "evaluation_data.csv", index=False
    )

    def make_pred(sd: float) -> np.ndarray:
        pred = base_price + rng.normal(0, sd, size=N_ROWS)
        return np.round(np.clip(pred, 25000, None), 2)

    for name, sd in (
        ("baseline_predictions.csv", 15000.0),
        ("candidate_regressed_predictions.csv", 32000.0),
        ("candidate_improved_predictions.csv", 9000.0),
    ):
        pd.DataFrame({"row_id": row_ids, "prediction": make_pred(sd)}).to_csv(out / name, index=False)


def main() -> None:
    generate_classification()
    generate_regression()
    print(f"Sample data written to {ROOT}")


if __name__ == "__main__":
    main()
