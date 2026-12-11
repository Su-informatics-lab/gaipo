"""scripts/plot_metrics.py on small benchmark and model folders (made-up metrics, no training)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plot_metrics", ROOT / "scripts/plot_metrics.py")
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)

ACC = {"mogonet": [0.90, 0.92, 0.94, 0.96, 0.98], "naive_bayes": [0.80, 0.82, 0.84, 0.86, 0.88],
       "random_forest": [0.91, 0.93, 0.95, 0.97, 0.99]}


def _folds(models=("mogonet", "naive_bayes", "random_forest"), auc_nan=False) -> pd.DataFrame:
    rows = []
    for m in models:
        for k, acc in enumerate(ACC[m], start=1):
            rows.append({"cancer_type": "Glioma", "portal": "pedcbio", "study_id": "pbta_all", "model": m,
                         "fold": k, "n_train": 80, "n_test": 20, "n_features": 10, "acc": acc,
                         "f1": acc - 0.02, "auc": np.nan if auc_nan else acc + 0.01, "seconds": 0.1})
    return pd.DataFrame(rows)


def _tree(tmp_path: Path, folds: pd.DataFrame, metrics: dict = None):
    bench = tmp_path / "benchmark/pedcbio/glioma/pbta_all"
    bench.mkdir(parents=True)
    folds.to_csv(bench / "cv_folds.csv", index=False)
    models = tmp_path / "models/pedcbio/glioma/pbta_all"
    models.mkdir(parents=True)
    if metrics is not None:
        with open(models / "metrics.json", "w") as f:
            json.dump({"cancer_type": "Glioma", "portal": "pedcbio", "study_id": "pbta_all", "n_test": 20,
                       "metrics": metrics}, f)
    return tmp_path / "benchmark", tmp_path / "models"


def test_summary_is_the_mean_and_sd_over_the_folds():
    folds = _folds()
    s1, s0 = pm.summarize_folds(folds, ddof=1), pm.summarize_folds(folds, ddof=0)
    assert list(s1.index) == ["mogonet", "naive_bayes", "random_forest"]
    assert s1.loc["mogonet", "n_folds"] == 5
    assert s1.loc["mogonet", "acc_mean"] == pytest.approx(0.94)
    assert s1.loc["mogonet", "acc_sd"] == pytest.approx(np.std(ACC["mogonet"], ddof=1))
    assert s0.loc["mogonet", "acc_sd"] == pytest.approx(np.std(ACC["mogonet"], ddof=0))
    assert s1.loc["naive_bayes", "f1_mean"] == pytest.approx(0.82)


def test_figures_are_written_for_every_study(tmp_path, monkeypatch, capsys):
    bench, models = _tree(tmp_path, _folds(), {"accuracy": 0.935, "macro_f1": 0.932, "auc": 0.971})
    out = tmp_path / "figures"
    monkeypatch.setattr("sys.argv", ["plot_metrics.py", "--benchmark-dir", str(bench), "--models-dir", str(models),
                                     "--out", str(out), "--dpi", "80"])
    pm.main()
    study = out / "pedcbio/glioma/pbta_all"
    for name in ("cv_metrics.png", "cv_metrics.pdf", "test_metrics.png", "test_metrics.pdf"):
        assert (study / name).stat().st_size > 1000, name
    assert "cv_metrics.png" in capsys.readouterr().out


def test_plotted_values_are_those_of_the_tables(tmp_path):
    folds = _folds()
    summary = pm.plot_cv(folds, "Glioma", tmp_path / "cv.png", ddof=1, dpi=60)
    expected = folds.groupby("model", sort=False)["auc"].agg(["mean", "std"])
    assert summary["auc_mean"].tolist() == pytest.approx(expected["mean"].tolist())
    assert summary["auc_sd"].tolist() == pytest.approx(expected["std"].tolist())
    values = pm.plot_test({"n_test": 20, "metrics": {"accuracy": 0.9, "macro_f1": 0.88, "auc": None}},
                          "Glioma", tmp_path / "test.png", dpi=60)
    assert values == {"acc": 0.9, "f1": 0.88}          # a missing metric is left out, not drawn as zero


def test_a_model_keeps_its_color_when_other_models_are_absent(tmp_path):
    extra = {}
    blue = pm.model_style("mogonet", extra)[1]
    aqua = pm.model_style("random_forest", extra)[1]
    assert (blue, aqua) == ("#257de0", "#00b894") and extra == {}
    new = pm.model_style("svm", extra)                   # a model added later takes the next free color
    assert new == ("svm", "#f2a600") and pm.model_style("svm", extra) == new
    pm.plot_cv(_folds(models=("random_forest",)), "one model", tmp_path / "one.png", dpi=60)
    assert (tmp_path / "one.png").exists()


def test_missing_auc_and_missing_inputs_do_not_fail(tmp_path, monkeypatch, capsys):
    summary = pm.plot_cv(_folds(auc_nan=True), "no AUC", tmp_path / "noauc.png", dpi=60)
    assert summary["auc_mean"].isna().all() and (tmp_path / "noauc.png").exists()
    monkeypatch.setattr("sys.argv", ["plot_metrics.py", "--benchmark-dir", str(tmp_path / "none"),
                                     "--models-dir", str(tmp_path / "none"), "--out", str(tmp_path / "out")])
    pm.main()
    assert "run benchmark" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
