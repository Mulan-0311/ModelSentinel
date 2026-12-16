"""Compare candidate metrics with baseline metrics."""
from __future__ import annotations

HIGHER_IS_BETTER = {"accuracy", "precision", "recall", "f1", "macro_f1", "r2"}
LOWER_IS_BETTER = {"mae", "rmse"}
KNOWN_METRICS = HIGHER_IS_BETTER | LOWER_IS_BETTER


def metric_direction(metric_name: str) -> str:
    """Return 'higher_is_better' or 'lower_is_better'."""
    if metric_name in HIGHER_IS_BETTER:
        return "higher_is_better"
    if metric_name in LOWER_IS_BETTER:
        return "lower_is_better"
    raise ValueError(f"Unknown metric: {metric_name!r}.")


def compute_deltas(baseline: dict, candidate: dict) -> dict[str, dict]:
    """Return per-metric baseline/candidate values, delta and improvement flag."""
    deltas: dict[str, dict] = {}
    for name, base_value in baseline.items():
        if name not in candidate:
            continue
        cand_value = candidate[name]
        direction = metric_direction(name)
        if base_value is None or cand_value is None:
            deltas[name] = {
                "baseline": base_value,
                "candidate": cand_value,
                "delta": None,
                "pct_change": None,
                "direction": direction,
                "improved": None,
                "note": "Not enough data to compute this metric.",
            }
            continue
        delta = float(cand_value) - float(base_value)
        pct = None if base_value == 0 else delta / abs(float(base_value))
        improved = delta > 0 if direction == "higher_is_better" else delta < 0
        deltas[name] = {
            "baseline": float(base_value),
            "candidate": float(cand_value),
            "delta": delta,
            "pct_change": pct,
            "direction": direction,
            "improved": improved,
            "note": None,
        }
    return deltas
