"""Configurable regression rules and the PASS / REGRESSION / INCONCLUSIVE decision."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from src.comparison.delta import KNOWN_METRICS, metric_direction
from src.data.validation import CLASSIFICATION as TASK_CLASSIFICATION
from src.data.validation import REGRESSION as TASK_REGRESSION

PASS = "PASS"
REGRESSION = "REGRESSION"
INCONCLUSIVE = "INCONCLUSIVE"
THRESHOLD_TYPES = ("absolute", "percentage")


@dataclass
class RegressionRule:
    metric_name: str
    threshold: float
    threshold_type: str = "absolute"  # "absolute" or "percentage"
    enabled: bool = True
    direction: str | None = None  # inferred from metric_name when None

    def __post_init__(self) -> None:
        if self.metric_name not in KNOWN_METRICS:
            raise ValueError(
                f"Unknown metric {self.metric_name!r}. Known metrics: {', '.join(sorted(KNOWN_METRICS))}."
            )
        if self.threshold_type not in THRESHOLD_TYPES:
            raise ValueError(f"threshold_type must be one of {', '.join(THRESHOLD_TYPES)}.")
        if self.threshold < 0:
            raise ValueError("threshold must be zero or positive.")
        if self.direction is None:
            self.direction = metric_direction(self.metric_name)
        elif self.direction not in ("higher_is_better", "lower_is_better"):
            raise ValueError("direction must be 'higher_is_better' or 'lower_is_better'.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RegressionRule":
        return cls(
            metric_name=data["metric_name"],
            threshold=float(data["threshold"]),
            threshold_type=data.get("threshold_type", "absolute"),
            enabled=bool(data.get("enabled", True)),
            direction=data.get("direction"),
        )


def default_rules(task_type: str) -> list[RegressionRule]:
    """Example defaults from the PRD: macro-F1 drop > 0.03, or MAE increase > 10%."""
    if task_type == TASK_CLASSIFICATION:
        return [RegressionRule("macro_f1", 0.03, "absolute")]
    if task_type == TASK_REGRESSION:
        return [RegressionRule("mae", 0.10, "percentage")]
    raise ValueError(f"Unknown task type: {task_type!r}.")


def _format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def evaluate_rule(rule: RegressionRule, deltas: dict[str, dict], n_rows: int) -> dict:
    """Apply one rule to the metric deltas. A threshold is breached only when exceeded."""
    info = deltas.get(rule.metric_name)
    result = {
        "metric_name": rule.metric_name,
        "direction": rule.direction,
        "threshold_type": rule.threshold_type,
        "threshold": rule.threshold,
        "enabled": rule.enabled,
        "baseline": None,
        "candidate": None,
        "degradation": None,
        "observed": None,
        "breached": False,
        "available": False,
        "reason": "",
    }
    if not rule.enabled:
        result["reason"] = "Rule is disabled."
        return result
    if info is None or info.get("baseline") is None or info.get("candidate") is None:
        result["reason"] = f"Metric {rule.metric_name} could not be calculated."
        return result

    base, cand = info["baseline"], info["candidate"]
    result["available"] = True
    # Positive degradation means the candidate got worse on this metric.
    degradation = (cand - base) if rule.direction == "lower_is_better" else (base - cand)
    result["baseline"] = base
    result["candidate"] = cand
    result["degradation"] = degradation

    if rule.threshold_type == "absolute":
        observed = max(degradation, 0.0)
    else:
        if base == 0:
            observed = 0.0 if degradation <= 0 else float("inf")
        else:
            observed = max(degradation / abs(base), 0.0)
    result["observed"] = observed if observed != float("inf") else None

    if degradation <= 0:
        result["reason"] = f"{rule.metric_name} did not get worse ({base:.4g} to {cand:.4g})."
        return result

    limit = rule.threshold
    # Small epsilon so a change exactly at the limit is not flagged by float rounding.
    breached = observed > limit + 1e-9
    result["breached"] = breached
    if rule.threshold_type == "absolute":
        limit_text = f"limit {limit:.4g}"
        observed_text = f"{degradation:.4g}"
    else:
        limit_text = f"limit {_format_pct(limit)}"
        observed_text = "any increase" if observed == float("inf") else _format_pct(observed)
    verb = "beyond" if breached else "within"
    result["reason"] = (
        f"{rule.metric_name} changed from {base:.4g} to {cand:.4g} "
        f"({observed_text} degradation, {limit_text}); {verb} the configured threshold."
    )
    return result


def decide(rule_results: list[dict], n_rows: int, min_rows: int, calculated_metrics: int) -> tuple[str, list[str]]:
    """Return (decision, reasons). Not enough data overrides PASS and REGRESSION."""
    enabled = [r for r in rule_results if r["enabled"]]
    breached = [r for r in enabled if r["breached"]]
    reasons: list[str] = [r["reason"] for r in breached]

    if not enabled:
        return INCONCLUSIVE, ["No enabled regression rules were configured."]
    if calculated_metrics == 0:
        return INCONCLUSIVE, ["No monitored metric could be calculated from the matched rows."]
    if n_rows < min_rows:
        reasons.insert(0, f"Only {n_rows} matched row(s); at least {min_rows} are required for a reliable decision.")
        return INCONCLUSIVE, reasons
    if breached:
        return REGRESSION, reasons
    return PASS, ["No configured regression threshold was breached."]
