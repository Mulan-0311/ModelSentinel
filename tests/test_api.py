from fastapi.testclient import TestClient

from backend.main import app
from sample_data.generate_sample_data import (
    generate_classification,
    generate_regression,
)


def _csv_bytes(text: str, name: str):
    return {"file": (name, text.encode(), "text/csv")}


def _create_project(client, name="Support sentiment", task_type="classification"):
    r = client.post("/projects", json={"name": name, "task_type": task_type})
    assert r.status_code == 201, r.text
    return r.json()


EVAL = "row_id,target\nr1,a\nr2,a\nr3,b\nr4,b\nr5,a\n"
BASE = "row_id,prediction\nr1,a\nr2,a\nr3,b\nr4,b\nr5,a\n"
CAND_BAD = "row_id,prediction\nr1,a\nr2,b\nr3,a\nr4,a\nr5,b\n"


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_project_validation_and_not_found(client):
    assert client.post("/projects", json={"name": "  ", "task_type": "classification"}).status_code == 422
    assert client.post("/projects", json={"name": "X", "task_type": "ranking"}).status_code == 422
    assert client.get("/projects/999").status_code == 404
    assert client.get("/evaluations/999").status_code == 404
    assert client.get("/evaluations/999/report").status_code == 404


def test_validate_dataset(client):
    ok = client.post("/datasets/validate", data={"task_type": "classification"}, files=_csv_bytes(EVAL, "eval.csv"))
    assert ok.status_code == 200
    assert ok.json()["valid"] is True
    assert ok.json()["rows"] == 5

    bad = client.post(
        "/datasets/validate",
        data={"task_type": "classification"},
        files=_csv_bytes("row_id,target\nr1,a\nr1,b\n", "eval.csv"),
    )
    assert bad.status_code == 200
    assert bad.json()["valid"] is False
    assert any("duplicate" in e.lower() for e in bad.json()["errors"])

    wrong_type = client.post("/datasets/validate", data={"task_type": "classification"}, files=_csv_bytes(EVAL, "eval.txt"))
    assert wrong_type.status_code == 422


def test_classification_evaluation_regression_and_report(client):
    project = _create_project(client)
    r = client.post(
        "/evaluations",
        data={"project_id": project["id"], "baseline_name": "v1", "candidate_name": "v2", "min_rows": 5},
        files={
            "evaluation_file": ("eval.csv", EVAL.encode(), "text/csv"),
            "baseline_file": ("base.csv", BASE.encode(), "text/csv"),
            "candidate_file": ("cand.csv", CAND_BAD.encode(), "text/csv"),
        },
    )
    assert r.status_code == 201, r.text
    run = r.json()
    assert run["decision"] == "REGRESSION"
    assert run["n_rows"] == 5
    assert run["baseline_metrics"]["accuracy"] == 1.0
    assert run["candidate_metrics"]["accuracy"] == 0.2
    assert run["rules"][0]["metric_name"] == "macro_f1"
    assert run["rules"][0]["breached"] is True
    interval = run["metrics"]["macro_f1"]["confidence_interval"]
    assert interval["method"] == "paired_bootstrap_percentile"
    assert interval["valid_resamples"] == interval["total_resamples"] == 1000
    assert interval["seed"] == 0
    assert run["diagnostics"]["counts"]["new_errors"] == 4

    fetched = client.get(f"/evaluations/{run['run_id']}").json()
    assert fetched["decision"] == "REGRESSION"
    assert fetched["metrics"]["macro_f1"]["confidence_interval"] == interval

    html = client.get(f"/evaluations/{run['run_id']}/report")
    assert html.status_code == 200
    assert "REGRESSION" in html.text
    assert "Macro-F1" in html.text
    assert "Paired bootstrap CI for degradation" in html.text
    assert "95% confidence" in html.text
    assert "seed 0" in html.text
    assert "Content-Disposition" in html.headers

    js = client.get(f"/evaluations/{run['run_id']}/report?format=json")
    assert js.status_code == 200
    assert js.json()["decision"] == "REGRESSION"
    assert js.json()["metrics"]["macro_f1"]["confidence_interval"] == interval

    history = client.get(f"/projects/{project['id']}/history")
    assert history.status_code == 200
    assert len(history.json()) == 1

    summary = client.get("/dashboard/summary").json()
    assert summary["decision_counts"]["REGRESSION"] == 1


def test_regression_evaluation_pass_and_custom_rules(client):
    project = _create_project(client, "House price", "regression")
    truth = "row_id,target\nr1,100\nr2,200\nr3,300\nr4,400\n"
    base = "row_id,prediction\nr1,100\nr2,200\nr3,300\nr4,400\n"
    cand = "row_id,prediction\nr1,104\nr2,208\nr3,312\nr4,416\n"
    files = {
        "evaluation_file": ("eval.csv", truth.encode(), "text/csv"),
        "baseline_file": ("base.csv", base.encode(), "text/csv"),
        "candidate_file": ("cand.csv", cand.encode(), "text/csv"),
    }
    # Default rule: MAE increase > 10%. Here MAE goes from 0 to 10, which is higher than 10%.
    r = client.post("/evaluations", data={"project_id": project["id"], "min_rows": 4}, files=files)
    assert r.status_code == 201, r.text
    run = r.json()
    # Baseline MAE is zero, so any increase breaches a percentage threshold.
    assert run["decision"] == "REGRESSION"
    assert run["metrics"]["mae"]["confidence_interval"]["upper"] > 0

    # A looser absolute rule passes.
    rules = '[{"metric_name": "mae", "threshold": 12, "threshold_type": "absolute"}]'
    r2 = client.post(
        "/evaluations", data={"project_id": project["id"], "min_rows": 4, "rules_json": rules}, files=files
    )
    assert r2.status_code == 201, r2.text
    assert r2.json()["decision"] == "PASS"

    # Small sample is inconclusive.
    r3 = client.post("/evaluations", data={"project_id": project["id"], "min_rows": 50}, files=files)
    assert r3.status_code == 201, r3.text
    assert r3.json()["decision"] == "INCONCLUSIVE"


def test_invalid_inputs_are_rejected(client):
    project = _create_project(client)
    base_files = lambda cand, ev=EVAL: {  # noqa: E731
        "evaluation_file": ("eval.csv", ev.encode(), "text/csv"),
        "baseline_file": ("base.csv", BASE.encode(), "text/csv"),
        "candidate_file": ("cand.csv", cand.encode(), "text/csv"),
    }

    mismatched = client.post(
        "/evaluations",
        data={"project_id": project["id"], "min_rows": 4},
        files=base_files("row_id,prediction\nr1,a\nr2,a\n"),
    )
    assert mismatched.status_code == 422
    assert "missing 3 row_id" in mismatched.text

    bad_rules = client.post(
        "/evaluations",
        data={"project_id": project["id"], "min_rows": 4, "rules_json": '[{"metric_name": "nope", "threshold": 1}]'},
        files=base_files(BASE),
    )
    assert bad_rules.status_code == 422

    missing_project = client.post(
        "/evaluations",
        data={"project_id": 12345, "min_rows": 4},
        files=base_files(BASE),
    )
    assert missing_project.status_code == 404

    not_csv = client.post(
        "/evaluations",
        data={"project_id": project["id"], "min_rows": 4},
        files={
            "evaluation_file": ("eval.txt", EVAL.encode(), "text/plain"),
            "baseline_file": ("base.csv", BASE.encode(), "text/csv"),
            "candidate_file": ("cand.csv", BASE.encode(), "text/csv"),
        },
    )
    assert not_csv.status_code == 422


def test_sample_data_end_to_end(client, tmp_path, monkeypatch):
    import sample_data.generate_sample_data as gen

    monkeypatch.setattr(gen, "ROOT", tmp_path)
    generate_classification()
    generate_regression()

    def _post(task, folder, cand_name):
        p = _create_project(client, folder, task)
        c = tmp_path / folder
        files = {
            "evaluation_file": ("evaluation_data.csv", (c / "evaluation_data.csv").read_bytes(), "text/csv"),
            "baseline_file": ("baseline_predictions.csv", (c / "baseline_predictions.csv").read_bytes(), "text/csv"),
            "candidate_file": (cand_name, (c / cand_name).read_bytes(), "text/csv"),
        }
        r = client.post("/evaluations", data={"project_id": p["id"]}, files=files)
        assert r.status_code == 201, r.text
        return r.json()

    assert _post("classification", "classification", "candidate_improved_predictions.csv")["decision"] == "PASS"
    assert _post("classification", "classification", "candidate_regressed_predictions.csv")["decision"] == "REGRESSION"
    assert _post("regression", "regression", "candidate_improved_predictions.csv")["decision"] == "PASS"
    regressed = _post("regression", "regression", "candidate_regressed_predictions.csv")
    assert regressed["decision"] == "REGRESSION"
    assert regressed["diagnostics"]["residuals"]["candidate"]["mean_abs_error"] > regressed["diagnostics"]["residuals"]["baseline"]["mean_abs_error"]
