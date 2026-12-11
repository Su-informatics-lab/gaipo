"""
plot_metrics.py - Figures of the evaluation metrics that the pipeline writes as tables.

Reads (written by the benchmark and graph_ai_model steps):
  <benchmark dir>/<portal>/<type>/<study_id>/cv_folds.csv   one row per model x test fold (acc, f1, auc)
  <models dir>/<portal>/<type>/<study_id>/metrics.json      trained model on the held-out test split

Writes, per study, under <out>/<portal>/<type>/<study_id>/:
  cv_metrics.png, cv_metrics.pdf      mean accuracy, macro F1 and AUC of each model over the test folds
                                      (bars), SD over the folds (whiskers, benchmark.sd_ddof) and the
                                      value of every fold (dots)
  test_metrics.png, test_metrics.pdf  accuracy, macro F1 and AUC of the trained model on the held-out
                                      test split

The numbers in the figures are those of cv_summary.csv / cv_summary.md and metrics.json, which stay
the tables to cite. A color belongs to a model (MOGONET blue, Naive Bayes orange, Random forest
aqua), whichever models were run.

Run from the repository root, after benchmark and/or graph_ai_model:
    python scripts/plot_metrics.py
    python scripts/plot_metrics.py --benchmark-dir data/analysis/benchmark --models-dir data/models \
        --out data/analysis/metrics_figures

Read-only with respect to the pipeline: it reads the tables above and writes figures.
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]

METRICS = (("acc", "Accuracy"), ("f1", "Macro F1"), ("auc", "AUC"))
JSON_KEYS = {"acc": "accuracy", "f1": "macro_f1", "auc": "auc"}       # names used in metrics.json
# model -> (label, color). The color is fixed per model, so a figure with fewer models keeps them.
MODEL_STYLE = {
    "mogonet": ("MOGONET", "#257de0"),
    "naive_bayes": ("Naive Bayes", "#f47230"),
    "random_forest": ("Random forest", "#00b894"),
}
EXTRA_COLORS = ("#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")  # models added later, in this order
INK, INK_2, GRID, BASELINE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
PX = 1.0 / 96.0                                    # one CSS pixel in inches
BAR_MAX, BAR_GAP, CORNER, LABEL_PAD = 24 * PX, 2 * PX, 4 * PX, 4 * PX
LABEL_PITCH = 0.36                                 # inches between bar centres that a value label needs


def model_style(model: str, extra: dict) -> tuple:
    """(label, color) of a model. Models not listed in MODEL_STYLE take the next free color in the
    order they are first seen (kept in `extra`); there is no color for a ninth model."""
    if model in MODEL_STYLE:
        return MODEL_STYLE[model]
    if model not in extra:
        if len(extra) >= len(EXTRA_COLORS):
            raise ValueError(f"[plot_metrics] no color left for model {model!r}; plot at most 8 models")
        extra[model] = (model.replace("_", " "), EXTRA_COLORS[len(extra)])
    return extra[model]


def summarize_folds(folds: pd.DataFrame, ddof: int = 1) -> pd.DataFrame:
    """Mean, SD and number of folds per model and metric, as benchmark.summarize computes them.
    Index: model (in the order of the file); columns: <metric>_mean, <metric>_sd, n_folds."""
    g = folds.groupby("model", sort=False)
    out = g.size().rename("n_folds").to_frame()
    for key, _ in METRICS:
        if key in folds.columns:
            out[f"{key}_mean"] = g[key].mean()
            out[f"{key}_sd"] = g[key].std(ddof=ddof)
    return out


def _axes(title: str, subtitle: str, n_groups: int, legend_rows: int = 0):
    """Figure with one axes of fixed size: metric groups on x, the 0-1 metric scale on y."""
    width, left, right, top, bottom, height = 7.2, 0.75, 0.25, 0.95, 0.55 + 0.32 * legend_rows, 3.3
    fig = plt.figure(figsize=(width, top + height + bottom), facecolor=SURFACE)
    ax = fig.add_axes([left / width, bottom / (top + height + bottom),
                       (width - left - right) / width, height / (top + height + bottom)])
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, n_groups)
    ax.set_ylim(0, 1.12)                           # room for the value labels above bars near 1
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK_2)
    ax.tick_params(axis="x", length=0, labelsize=11, labelcolor=INK, pad=6)
    ax.set_ylabel("Metric value", fontsize=10, color=INK_2)
    fig.text(left / width, 1 - 0.32 / fig.get_figheight(), title, fontsize=13, color=INK,
             ha="left", va="center", fontweight="bold")
    fig.text(left / width, 1 - 0.62 / fig.get_figheight(), subtitle, fontsize=10, color=INK_2,
             ha="left", va="center")
    return fig, ax


def _units_per_inch(ax) -> tuple:
    """Data units per inch along x and y of an axes whose limits are set."""
    box = ax.get_position()
    w_in, h_in = box.width * ax.figure.get_figwidth(), box.height * ax.figure.get_figheight()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return (x1 - x0) / w_in, (y1 - y0) / h_in


def _bar(ax, x: float, width: float, height: float, color: str) -> None:
    """Bar from the baseline to `height`, centred on x: rounded at the data end, square at the baseline."""
    ux, uy = _units_per_inch(ax)
    rx, ry = min(CORNER * ux, width / 2), min(CORNER * uy, height)
    l, r, t = x - width / 2, x + width / 2, height
    verts = [(l, 0), (l, t - ry), (l, t), (l + rx, t), (r - rx, t), (r, t), (r, t - ry), (r, 0), (l, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO,
             MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=2))


def _save(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    fig.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)
    plt.close(fig)


def plot_cv(folds: pd.DataFrame, title: str, path: Path, ddof: int = 1, dpi: int = 300) -> pd.DataFrame:
    """Grouped bars of the cross-validation metrics: one group per metric, one bar per model (mean over
    the test folds), a whisker of one SD each way and a dot per fold. Returns the plotted summary."""
    summary = summarize_folds(folds, ddof)
    models = list(summary.index)
    metrics = [(k, name) for k, name in METRICS if f"{k}_mean" in summary and summary[f"{k}_mean"].notna().any()]
    n_folds = int(summary["n_folds"].max())
    fig, ax = _axes(title, f"Mean over the {n_folds} test folds. Whiskers: SD. Dots: folds.", len(metrics),
                    legend_rows=1)
    ux, uy = _units_per_inch(ax)
    pitch = min(0.8 / max(len(models), 1), LABEL_PITCH * ux)           # distance between bar centres
    bar_w = min(BAR_MAX * ux, pitch - BAR_GAP * ux)
    labels = pitch >= 0.9 * LABEL_PITCH * ux                           # too many models: values stay in the tables
    extra, handles = {}, []
    for j, model in enumerate(models):
        label, color = model_style(model, extra)
        handles.append(Line2D([], [], marker="s", linestyle="none", markersize=9, color=color, label=label))
        for i, (key, _) in enumerate(metrics):
            mean, sd = summary.loc[model, f"{key}_mean"], summary.loc[model, f"{key}_sd"]
            if pd.isna(mean):
                continue
            x = i + 0.5 + (j - (len(models) - 1) / 2) * pitch
            _bar(ax, x, bar_w, float(mean), color)
            vals = folds.loc[folds["model"] == model, key].dropna().to_numpy(dtype=float)
            offs = np.linspace(-0.28, 0.28, len(vals)) * bar_w if len(vals) > 1 else np.zeros(len(vals))
            ax.plot(x + offs, vals, linestyle="none", marker="o", markersize=4.5, markerfacecolor=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3)
            top = float(mean)
            if pd.notna(sd) and sd > 0:
                ax.errorbar(x, mean, yerr=sd, color=INK, linewidth=1.0, capsize=3, capthick=1.0, zorder=4)
                top = float(mean + sd)
            if labels:
                ax.text(x, max([top] + list(vals)) + LABEL_PAD * uy, f"{mean:.2f}", ha="center", va="bottom",
                        fontsize=9, color=INK, zorder=5)
    ax.set_xticks([i + 0.5 for i in range(len(metrics))])
    ax.set_xticklabels([name for _, name in metrics])
    leg = fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=10,
                     handletextpad=0.3, columnspacing=1.6, bbox_to_anchor=(0.5, 0.02))
    for text in leg.get_texts():
        text.set_color(INK)
    _save(fig, path, dpi)
    return summary


def plot_test(record: dict, title: str, path: Path, dpi: int = 300) -> dict:
    """Bars of the held-out test-split metrics of the trained model (metrics.json). One model, so one
    color and no legend. Returns the plotted values."""
    values = {k: (record.get("metrics") or {}).get(JSON_KEYS[k]) for k, _ in METRICS}
    metrics = [(k, name) for k, name in METRICS if values[k] is not None and not pd.isna(values[k])]
    n_test = record.get("n_test")
    subtitle = "Trained model on the held-out test split" + (f" (n = {n_test})." if n_test else ".")
    fig, ax = _axes(title, subtitle, len(metrics))
    ux, uy = _units_per_inch(ax)
    color = MODEL_STYLE["mogonet"][1]
    for i, (key, _) in enumerate(metrics):
        v = float(values[key])
        _bar(ax, i + 0.5, BAR_MAX * ux, v, color)
        ax.text(i + 0.5, v + LABEL_PAD * uy, f"{v:.2f}", ha="center", va="bottom", fontsize=9,
                color=INK, zorder=5)
    ax.set_xticks([i + 0.5 for i in range(len(metrics))])
    ax.set_xticklabels([name for _, name in metrics])
    _save(fig, path, dpi)
    return {k: float(values[k]) for k, _ in metrics}


def _config() -> dict:
    path = Path(os.getenv("CONFIG_PATH", ROOT / "config/pipeline_config.yaml"))
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _study_title(rel: Path, cancer_type: str = None) -> str:
    """'<cancer type> (<portal>:<study_id>)' from a <portal>/<type>/<study_id> folder."""
    portal, ct_slug, study_id = rel.parts[-3:]
    return f"{cancer_type or ct_slug.replace('_', ' ')} ({portal}:{study_id})"


def main() -> None:
    cfg = _config()
    bench = cfg.get("benchmark") or {}
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark-dir", default=str(bench.get("out_dir", "data/analysis/benchmark")))
    ap.add_argument("--models-dir", default=str((cfg.get("model_mogonet") or {}).get("checkpoints_dir", "data/models")))
    ap.add_argument("--out", default="data/analysis/metrics_figures")
    ap.add_argument("--sd-ddof", type=int, choices=(0, 1), default=int(bench.get("sd_ddof", 1)),
                    help="SD over the folds: 1 = sample SD (default), 0 = population SD")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    bench_dir, models_dir, out = Path(args.benchmark_dir), Path(args.models_dir), Path(args.out)

    written = []
    for f in sorted(bench_dir.glob("*/*/*/cv_folds.csv")):
        folds = pd.read_csv(f)
        rel = f.parent.relative_to(bench_dir)
        ct = str(folds["cancer_type"].iloc[0]) if "cancer_type" in folds.columns and len(folds) else None
        n = int(folds["fold"].nunique()) if "fold" in folds.columns else int(folds.groupby("model").size().max())
        target = out / rel / "cv_metrics.png"
        plot_cv(folds, f"{_study_title(rel, ct)}: {n}-fold cross-validation", target, args.sd_ddof, args.dpi)
        written.append(target)
    for f in sorted(models_dir.glob("*/*/*/metrics.json")):
        with open(f, "r") as fh:
            record = json.load(fh)
        rel = f.parent.relative_to(models_dir)
        target = out / rel / "test_metrics.png"
        plot_test(record, f"{_study_title(rel, record.get('cancer_type'))}: test split", target, args.dpi)
        written.append(target)

    if not written:
        print(f"[plot_metrics] no cv_folds.csv under {bench_dir} and no metrics.json under {models_dir}; "
              "run benchmark and/or graph_ai_model first.")
        return
    for p in written:
        print(f"[plot_metrics] wrote {p} and {p.with_suffix('.pdf').name}")


if __name__ == "__main__":
    main()
