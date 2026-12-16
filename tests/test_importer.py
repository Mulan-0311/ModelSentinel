import pytest

from src.data.importer import import_dataset
from src.data.validation import ValidationError


def test_import_dataset_maps_custom_columns():
    content = b"id,label,segment\nr1,a,x\nr2,b,y\n"
    out = import_dataset(content, "my.csv", "classification", row_id_column="id", target_column="label")
    assert out["row_count"] == 2
    assert out["frame"]["row_id"].tolist() == ["r1", "r2"]
    assert out["frame"]["target"].tolist() == ["a", "b"]
    assert out["columns"] == ["row_id", "target", "segment"]
    assert "row_id,target,segment" in out["content"].decode()


def test_import_dataset_keeps_row_id_as_text():
    content = b"row_id,target,segment\n001,a,x\n2,b,y\n"
    out = import_dataset(content, "my.csv", "classification")
    assert out["frame"]["row_id"].tolist() == ["001", "2"]
    # The stored CSV must keep the leading zero too.
    assert "\n001," in out["content"].decode()


def test_import_dataset_rejects_bad_inputs():
    with pytest.raises(ValidationError) as exc:
        import_dataset(b"row_id,target\nr1,a\n", "my.txt", "classification")
    assert ".csv" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        import_dataset(b"", "my.csv", "classification")
    assert "empty" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        import_dataset(b"row_id,target\nr1,a\n", "my.csv", "classification", target_column="label")
    assert "not found" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        import_dataset(b"row_id,target\nr1,a\n", "my.csv", "classification", row_id_column="target", target_column="target")
    assert "cannot both map" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        import_dataset(b"row_id,target\nr1,1\nr2,nope\n", "my.csv", "regression")
    assert "not numeric" in str(exc.value)


def test_import_list_and_evaluate_with_imported_dataset(client):
    project = client.post("/projects", json={"name": "Sentiment", "task_type": "classification"}).json()
    other = client.post("/projects", json={"name": "Other", "task_type": "classification"}).json()
    truth = "row_id,target\n001,a\n002,a\n003,b\n004,b\n005,a\n"
    base = "row_id,prediction\n001,a\n002,a\n003,b\n004,b\n005,a\n"
    cand = "row_id,prediction\n001,a\n002,b\n003,a\n004,a\n005,b\n"

    r = client.post(
        "/datasets/import",
        data={"project_id": project["id"]},
        files={"file": ("truth.csv", truth.encode(), "text/csv")},
    )
    assert r.status_code == 201, r.text
    dataset = r.json()
    assert dataset["row_count"] == 5
    assert dataset["columns"] == ["row_id", "target"]
    assert dataset["project_name"] == "Sentiment"

    listed = client.get("/datasets", params={"project_id": project["id"]}).json()
    assert [d["id"] for d in listed] == [dataset["id"]]
    assert client.get(f"/datasets/{dataset['id']}").status_code == 200
    assert client.get("/datasets/999").status_code == 404
    assert client.get("/datasets/999/preview").status_code == 404
    assert client.get("/datasets", params={"project_id": other["id"]}).json() == []

    preview = client.get(f"/datasets/{dataset['id']}/preview", params={"limit": 2})
    assert preview.status_code == 200
    preview_json = preview.json()
    assert preview_json["filename"] == "truth.csv"
    assert preview_json["total_rows"] == 5
    assert preview_json["columns"] == ["row_id", "target"]
    assert preview_json["rows"] == [{"row_id": "001", "target": "a"}, {"row_id": "002", "target": "a"}]

    bad = client.post(
        "/datasets/import",
        data={"project_id": project["id"]},
        files={"file": ("truth.csv", b"row_id,target\nr1,a\nr1,b\n", "text/csv")},
    )
    assert bad.status_code == 422
    missing_project = client.post(
        "/datasets/import",
        data={"project_id": 9999},
        files={"file": ("truth.csv", truth.encode(), "text/csv")},
    )
    assert missing_project.status_code == 404

    prediction_files = {
        "baseline_file": ("base.csv", base.encode(), "text/csv"),
        "candidate_file": ("cand.csv", cand.encode(), "text/csv"),
    }
    # Run an evaluation using the imported dataset instead of uploading ground truth again.
    # Leading-zero row IDs must still match the prediction files.
    ev = client.post(
        "/evaluations",
        data={"project_id": project["id"], "dataset_id": dataset["id"], "min_rows": 5},
        files=prediction_files,
    )
    assert ev.status_code == 201, ev.text
    run = ev.json()
    assert run["decision"] == "REGRESSION"
    assert run["n_rows"] == 5
    assert run["dataset_filename"] == "truth.csv"
    assert run["dataset_id"] == dataset["id"]
    assert len(client.get("/datasets", params={"project_id": project["id"]}).json()) == 1

    uploaded = client.post(
        "/evaluations",
        data={"project_id": project["id"], "min_rows": 5},
        files={
            **prediction_files,
            "evaluation_file": ("truth.csv", truth.encode(), "text/csv"),
        },
    )
    assert uploaded.status_code == 201, uploaded.text
    assert uploaded.json()["dataset_id"] is None

    # Passing both ground-truth inputs is rejected.
    both = client.post(
        "/evaluations",
        data={"project_id": project["id"], "dataset_id": dataset["id"], "min_rows": 5},
        files={
            **prediction_files,
            "evaluation_file": ("truth.csv", truth.encode(), "text/csv"),
        },
    )
    assert both.status_code == 422

    # A dataset from another project is rejected, and ground-truth input is required.
    other_dataset = client.post(
        "/datasets/import",
        data={"project_id": other["id"]},
        files={"file": ("truth.csv", truth.encode(), "text/csv")},
    ).json()
    mismatch = client.post(
        "/evaluations",
        data={"project_id": project["id"], "dataset_id": other_dataset["id"], "min_rows": 5},
        files=prediction_files,
    )
    assert mismatch.status_code == 422
    no_truth = client.post(
        "/evaluations",
        data={"project_id": project["id"], "min_rows": 5},
        files=prediction_files,
    )
    assert no_truth.status_code == 422
