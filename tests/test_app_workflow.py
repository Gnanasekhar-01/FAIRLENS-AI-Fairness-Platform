from pathlib import Path

from streamlit.testing.v1 import AppTest

from fairlens.data.dataset_loader import generate_synthetic_dataset


def _click_button(at, label):
    button = next(button for button in at.button if button.label == label)
    button.click().run()


def test_uploaded_audit_report_and_download_controls(tmp_path, monkeypatch):
    workspace = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)

    dataset = generate_synthetic_dataset(260, random_state=47)
    dataset.loc[[3, 10], "income_high"] = float("nan")
    csv_bytes = dataset.to_csv(index=False).encode("utf-8")

    app = AppTest.from_file(str(workspace / "app.py"), default_timeout=120).run()
    app.radio[0].set_value("Dataset Explorer").run()
    app.file_uploader[0].upload("uploaded-audit.csv", csv_bytes, "text/csv").run()
    app.radio[0].set_value("Model Training").run()
    _click_button(app, "Train baseline model")

    assert not app.exception
    baseline = app.session_state["baseline_result"]
    assert baseline["dataset_name"] == "uploaded-audit.csv"
    assert baseline["dataset_kind"] == "uploaded"
    assert baseline["prepared"]["excluded_target_rows"] == 2
    audit_history = tmp_path / "audit_history.json"
    assert audit_history.exists()
    original_predictions = baseline["result"]["y_pred"].copy()

    app.radio[0].set_value("Bias Mitigation").run()
    _click_button(app, "Apply mitigation")
    assert "reweighing" in app.session_state["mitigation_results"]

    app.selectbox[0].set_value("threshold_optimization").run()
    _click_button(app, "Apply mitigation")
    assert "threshold_optimization:demographic_parity" in app.session_state["mitigation_results"]
    assert (app.session_state["baseline_result"]["result"]["y_pred"] == original_predictions).all()

    app.radio[0].set_value("Experimental Results Manager").run()
    assert not app.exception
    _click_button(app, "Record current baseline and completed mitigations")
    experiment_db = tmp_path / "experiment_results.sqlite3"
    assert experiment_db.exists()
    from fairlens.core.experiment_manager import load_experiment_records

    stored_records = load_experiment_records(experiment_db)
    assert {record["experiment_type"] for record in stored_records} == {
        "baseline",
        "reweighing",
        "threshold_optimization:demographic_parity",
    }
    assert len({record["capture_id"] for record in stored_records}) == 1
    assert any(
        button.label == "Download consolidated comparison CSV"
        for button in app.get("download_button")
    )

    app.radio[0].set_value("Audit Report").run()
    assert not app.exception
    download_labels = {button.label for button in app.get("download_button")}
    assert {
        "Download fairness metrics CSV",
        "Download comparison CSV",
        "Download mitigated predictions CSV",
        "Download audit config JSON",
    }.issubset(download_labels)

    _click_button(app, "Generate PDF report")
    report_path = tmp_path / "reports" / "fairlens_audit_report.pdf"
    assert report_path.exists()
    assert report_path.read_bytes().startswith(b"%PDF")
    assert not app.exception

    changed_dataset = dataset.copy()
    changed_dataset["age"] = changed_dataset["age"] + 1
    app.radio[0].set_value("Dataset Explorer").run()
    app.file_uploader[0].upload(
        "replacement-audit.csv",
        changed_dataset.to_csv(index=False).encode("utf-8"),
        "text/csv",
    ).run()
    assert app.session_state["baseline_result"] is None
    assert app.session_state["mitigation_results"] == {}
    assert app.session_state["dataset_name"] == "replacement-audit.csv"

    app.radio[0].set_value("Model Training").run()
    _click_button(app, "Train baseline model")
    assert app.session_state["baseline_result"] is not None
    model_select = next(item for item in app.selectbox if item.label == "Model")
    model_select.set_value("random_forest").run()
    assert app.session_state["baseline_result"] is None
    assert app.session_state["mitigation_results"] == {}
