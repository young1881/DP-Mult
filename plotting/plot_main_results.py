#!/usr/bin/env python3
"""Regenerate the two utility-curve figures from `results_paper/*.csv`.

    python plotting/plot_main_results.py [--out-dir DIR] [--results-dir DIR]

Outputs `utility_curves_vision.png` (2 backbones x 3 datasets) and
`utility_curves_language.png` (the two multiplicative families against the
common additive reference). The CSVs are the single source of truth: nothing is
hardcoded here, so re-running a sweep and re-exporting the CSVs is enough to
refresh the figures.

These supplementary plots show the released seed-0 measurements, including
DP-Mult-Adapt. The horizontal axis uses the raw calibration budget.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# --- Geometry -------------------------------------------------------------
TEXTWIDTH_IN = 7.00
VISION_WIDTH = 0.88 * TEXTWIDTH_IN  # 6.16 in
LANGUAGE_WIDTH = 0.78 * TEXTWIDTH_IN  # 5.46 in

FS_TICK = 7.0
FS_LABEL = 8.0
FS_TITLE = 8.5
FS_LEGEND = 7.5
FS_ANNOT = 6.5

# Paper labels also identify rows in each results table.
ADD = "Add-Gauss"
STATIC = "DP-Mult"
ADAPT = "DP-Mult-Adapt"

# Colour scheme after a published four-colour palette (Cheong et al., Cell 2023:
# #55B7E6 / #193E8F / #E53528 / #F09739), extended with a neutral grey. The
# mapping is semantic and survives greyscale printing:
#   hue        -> mechanism family (grey additive, warm fixed W, cool trained W)
#   darkness   -> density: the darker and thicker the line, the larger kappa
#   line style -> adaptivity (solid for the trained W, dashed for the fixed one)
# Both figures obey the same darkness-to-density rule, even though the two
# sweeps use different density grids ({10, 100}% in vision, {0.1, 1, 10}% in
# language), so a reader carries one legend convention across them.
C_ADD = "#828D93"  # neutral grey: the baseline should recede
C_STATIC_LIGHT = "#F09739"
C_STATIC_MID = "#E53528"
C_STATIC_DARK = "#982C2C"
C_ADAPT_LIGHT = "#55B7E6"
C_ADAPT_MID = "#2681B6"
C_ADAPT_DARK = "#193E8F"
C_CLEAN = "#000000"  # the no-noise ceiling: a thin black dash-dot rule, distinct from the grey Add-Gauss baseline
CLEAN_STYLE = dict(color=C_CLEAN, linestyle=(0, (6, 2, 1, 2)), linewidth=0.9)
CLEAN_LABEL = "Clean"

# (label, method, sparsity, colour, linestyle, marker, filled, linewidth, zorder)
# kappa = 100% is the densest vision setting, so it takes the darkest hue and
# the heaviest stroke.
VISION_SERIES = [
    (ADD, "Add-Gauss", None, C_ADD, (0, (6, 2)), "x", True, 1.1, 2),
    (f"{STATIC} (10\\%)", "DP-Mult", 0.1, C_STATIC_LIGHT, (0, (4, 1.6)), "s", False, 1.1, 3),
    (f"{STATIC} (100\\%)", "DP-Mult", 1.0, C_STATIC_DARK, (0, (1.5, 1.2)), "s", True, 1.3, 3),
    (f"{ADAPT} (10\\%)", "DP-Mult-Adapt", 0.1, C_ADAPT_LIGHT, "-", "o", False, 1.2, 4),
    (f"{ADAPT} (100\\%)", "DP-Mult-Adapt", 1.0, C_ADAPT_DARK, "-", "o", True, 1.7, 5),
]

# Language: kappa = 10% is the densest setting here (the reverse of vision), so
# it is the one that takes the darkest hue and the heaviest stroke.
LANGUAGE_FAMILIES = (
    ("DP-Mult", STATIC, [C_STATIC_LIGHT, C_STATIC_MID, C_STATIC_DARK]),
    ("DP-Mult-Adapt", ADAPT, [C_ADAPT_LIGHT, C_ADAPT_MID, C_ADAPT_DARK]),
)
# (label, density, marker, filled, linestyle, linewidth)
LANGUAGE_DENSITIES = [
    ("0.1\\%", 0.001, "o", False, (0, (1.5, 1.2)), 1.1),
    ("1\\%", 0.01, "s", False, (0, (4, 1.6)), 1.2),
    ("10\\%", 0.1, "^", True, "-", 1.7),
]

EPS_NLP_MAX = 15000
# Ticks are thinned to the decades plus the endpoints: a log axis with every
# swept budget labelled overlaps at this figure width.
VISION_TICKS = [100, 500, 1000, 2000, 5000]
LANGUAGE_TICKS = [100, 1000, 10000]

CV_DATASETS = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("eurosat", "EuroSAT")]
CV_BACKBONES = [
    ("vision_resnet18.csv", "resnet18", "ResNet-18"),
    ("vision_vit_b16.csv", "vit_b16", "ViT-B/16"),
]


def configure_style(use_tex: bool) -> None:
    rc = matplotlib.rcParams
    rc["text.usetex"] = use_tex
    rc["font.family"] = "serif"
    if use_tex:
        rc["font.serif"] = ["Computer Modern Roman"]
    else:
        rc["font.serif"] = ["Times New Roman", "DejaVu Serif"]
        rc["mathtext.fontset"] = "cm"
    rc["axes.linewidth"] = 0.6
    rc["axes.labelsize"] = FS_LABEL
    rc["axes.titlesize"] = FS_TITLE
    rc["xtick.labelsize"] = FS_TICK
    rc["ytick.labelsize"] = FS_TICK
    rc["xtick.direction"] = "in"
    rc["ytick.direction"] = "in"
    rc["xtick.major.size"] = 2.5
    rc["ytick.major.size"] = 2.5
    rc["xtick.major.width"] = 0.6
    rc["ytick.major.width"] = 0.6
    rc["xtick.minor.visible"] = False
    rc["legend.fontsize"] = FS_LEGEND
    rc["legend.frameon"] = False
    rc["legend.handlelength"] = 2.4
    rc["legend.columnspacing"] = 1.4
    rc["legend.handletextpad"] = 0.5
    rc["lines.markersize"] = 3.0
    rc["lines.markeredgewidth"] = 0.9
    rc["savefig.dpi"] = 300


def enable_latex() -> bool:
    """Use LaTeX for text when a working toolchain is present."""
    try:
        if not (shutil.which("latex") and shutil.which("dvipng")):
            raise RuntimeError("latex/dvipng not found")
        configure_style(True)
        fig = plt.figure()
        fig.text(0.5, 0.5, r"$\epsilon$")
        fig.canvas.draw()
        plt.close(fig)
        return True
    except Exception:
        configure_style(False)
        return False


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = {ADD, STATIC, ADAPT, CLEAN_LABEL}
    unknown = {row["method"] for row in rows} - labels
    if unknown:
        raise ValueError(f"Unexpected methods in {path}: {unknown}")
    return rows


def _f(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def series(
    rows: list[dict[str, str]],
    dataset: str,
    model: str,
    method: str,
    sparsity: float | None,
    epsilons: list[float],
) -> list[float | None]:
    index: dict[float, float] = {}
    for row in rows:
        if row["dataset"] != dataset or row["model"] != model or row["method"] != method:
            continue
        if sparsity is not None:
            row_sp = _f(row.get("sparsity"))
            if row_sp is None or abs(row_sp - sparsity) > 1e-12:
                continue
        eps, acc = _f(row.get("epsilon")), _f(row.get("best_test_acc"))
        if eps is not None and acc is not None:
            index[eps] = acc
    return [index.get(float(e)) for e in epsilons]


def clean_baseline(rows, dataset: str, model: str) -> float | None:
    for row in rows:
        if row["dataset"] == dataset and row["model"] == model and row["method"] == "Clean":
            return _f(row.get("best_test_acc"))
    return None


def budget_grid(rows, dataset: str, model: str) -> list[float]:
    values = {
        eps
        for row in rows
        if row["dataset"] == dataset
        and row["model"] == model
        and (eps := _f(row.get("epsilon"))) is not None
    }
    return sorted(values)


def _draw(ax, xs, ys, *, color, linestyle, marker, filled, linewidth, zorder, label=None):
    """Plot the budgets that have a value, leaving genuine gaps as gaps."""
    pairs = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if not pairs:
        return
    ax.plot(
        [p[0] for p in pairs],
        [p[1] for p in pairs],
        color=color,
        linestyle=linestyle,
        marker=marker,
        markerfacecolor=(color if filled else "white"),
        markeredgecolor=color,
        linewidth=linewidth,
        zorder=zorder,
        label=label,
        clip_on=True,
    )


def _finish_axes(ax, ticks: list[int], *, show_xlabel: bool) -> None:
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.tick_params(axis="x", which="minor", bottom=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, which="major", axis="both", color="#d9d9d9", linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
    if show_xlabel:
        ax.set_xlabel(r"Privacy budget $\epsilon$")


def save_figure(fig, out_path: Path) -> None:
    for label in fig.findobj(matplotlib.text.Text):
        if not label.get_usetex():
            label.set_text(label.get_text().replace(r"\%", "%"))
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)


def plot_vision(results_dir: Path, out_path: Path) -> None:
    n_rows, n_cols = len(CV_BACKBONES), len(CV_DATASETS)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(VISION_WIDTH, 3.75),
        sharex=False,
        sharey="row",
    )

    for r, (csv_name, model, backbone_label) in enumerate(CV_BACKBONES):
        rows = load_rows(results_dir / csv_name)
        for c, (dataset, dataset_label) in enumerate(CV_DATASETS):
            ax = axes[r][c]
            epsilons = budget_grid(rows, dataset, model)

            clean = clean_baseline(rows, dataset, model)
            if clean is not None:
                ax.axhline(clean, zorder=1, **CLEAN_STYLE)

            for label, method, sp, color, ls, mk, filled, lw, zo in VISION_SERIES:
                _draw(
                    ax,
                    epsilons,
                    series(rows, dataset, model, method, sp, epsilons),
                    color=color,
                    linestyle=ls,
                    marker=mk,
                    filled=filled,
                    linewidth=lw,
                    zorder=zo,
                    label=label if (r == 0 and c == 0) else None,
                )

            _finish_axes(ax, VISION_TICKS, show_xlabel=(r == n_rows - 1))
            if r == 0:
                ax.set_title(dataset_label, pad=3)
            if c == 0:
                ax.set_ylabel(f"{backbone_label}\nTest accuracy (\\%)")

    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(Line2D([], [], **CLEAN_STYLE))
    labels.append(CLEAN_LABEL)
    # Three columns, two rows: a single row of six entries is wider than the
    # figure and would make the saved bounding box exceed the width the paper
    # renders it at, undoing the point-size matching above.
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.02),
        labelspacing=0.3,
    )
    fig.tight_layout(pad=0.4, rect=(0, 0.10, 1, 1))
    save_figure(fig, out_path)
    plt.close(fig)


def plot_language(results_dir: Path, out_path: Path) -> None:
    rows = load_rows(results_dir / "nlp_sst2.csv")
    dataset, model = "sst2", "bert_base"
    epsilons = [e for e in budget_grid(rows, dataset, model) if e <= EPS_NLP_MAX]

    add_series = series(rows, dataset, model, "Add-Gauss", None, epsilons)
    clean = clean_baseline(rows, dataset, model)

    fig, axes = plt.subplots(1, 2, figsize=(LANGUAGE_WIDTH, 2.45), sharey=True)

    for ax, (method, name, palette) in zip(axes, LANGUAGE_FAMILIES):
        if clean is not None:
            ax.axhline(clean, zorder=1, **CLEAN_STYLE)

        _draw(
            ax,
            epsilons,
            add_series,
            color=C_ADD,
            linestyle=(0, (6, 2)),
            marker="x",
            filled=True,
            linewidth=1.1,
            zorder=2,
            label=ADD if method == "DP-Mult" else None,
        )
        for i, (density_label, density, marker, filled, ls, lw) in enumerate(LANGUAGE_DENSITIES):
            _draw(
                ax,
                epsilons,
                series(rows, dataset, model, method, density, epsilons),
                color=palette[i],
                linestyle=ls,
                marker=marker,
                filled=filled,
                linewidth=lw,
                zorder=3 + i,
                label=f"{name} ({density_label})",
            )

        _finish_axes(ax, LANGUAGE_TICKS, show_xlabel=True)
        ax.set_title(name, pad=3)

    axes[0].set_ylabel("Validation accuracy (\\%)")

    # Shared bottom legend, matching the vision figure: Add-Gauss is drawn in
    # both panels but appears once, and the no-noise rule is named here rather
    # than annotated inside the axes.
    handles, labels = [], []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if clean is not None:
        handles.append(Line2D([], [], **CLEAN_STYLE))
        labels.append(CLEAN_LABEL)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.015),
        labelspacing=0.3,
    )
    fig.tight_layout(pad=0.4, rect=(0, 0.13, 1, 1))
    save_figure(fig, out_path)
    plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(here.parent / "results_paper"))
    parser.add_argument("--out-dir", default=str(here.parent / "figures"))
    parser.add_argument("--latex", action="store_true", help="Use LaTeX if installed")
    args = parser.parse_args()

    results_dir, out_dir = Path(args.results_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.latex and enable_latex():
        mode = "usetex"
    else:
        configure_style(False)
        mode = "mathtext"

    vision_path = out_dir / "utility_curves_vision.png"
    plot_vision(results_dir, vision_path)
    print(f"[done] vision:   {vision_path} ({mode}, {VISION_WIDTH:.2f}in wide)")

    language_path = out_dir / "utility_curves_language.png"
    plot_language(results_dir, language_path)
    print(f"[done] language: {language_path} ({mode}, {LANGUAGE_WIDTH:.2f}in wide)")


if __name__ == "__main__":
    main()
