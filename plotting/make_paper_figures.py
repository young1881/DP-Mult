#!/usr/bin/env python3
"""Regenerate the paper figures and LaTeX table rows from ``results_paper/``.

Writes:
- ``vision_final.pdf``         (ResNet-18 & ViT-B/16 accuracy across 6 shared budgets)
- ``learning_final.pdf``       (Learning curves and per-seed paired gains over Add-Gauss)
- ``text_final.pdf``           (All 8 padding-free text configs across 6 shared budgets)
- ``recoveryrows.tex``         (AG News Tiny-12 exact 12-token recovery at eps_chi = 12.76)
- ``rep_comparison_rows.tex``  (14-configuration representative comparison table rows)

Pass ``--readme-pngs`` to also save PNG previews under ``figures/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

BLUE = "#124f96"
ORANGE = "#be4b12"
TEAL = "#008579"
PURPLE = "#78509c"
GREY = "#5d6773"
EPS_LBL = r"$\varepsilon_\chi$"

STYLES = {
    "main": dict(
        color=BLUE, ls="-", marker="o", lw=1.65, ms=4.0, mec="white", mew=0.45, zorder=5
    ),
    "add": dict(
        color=ORANGE, ls=(0, (3.5, 2.2)), marker="^", lw=1.45, ms=4.8, mec="white", mew=0.45,
        zorder=4,
    ),
    "lap": dict(
        color=TEAL, ls=(0, (4, 1.8, 1.2, 1.8)), marker="s", lw=1.15, ms=3.5, mfc="white",
        mec=TEAL, mew=0.9, zorder=3,
    ),
    "dl": dict(
        color=PURPLE, ls=(0, (1.6, 1.8)), marker="D", lw=1.15, ms=3.3, mfc="white",
        mec=PURPLE, mew=0.85, zorder=2,
    ),
    "clean": dict(color=GREY, ls=(0, (1.2, 2.3)), marker=None, lw=1.2, zorder=1),
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9.6,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.axisbelow": True,
            "axes.edgecolor": "#73818d",
            "axes.labelcolor": "#1b2c40",
            "xtick.color": "#283749",
            "ytick.color": "#283749",
            "text.color": "#17283b",
            "xtick.major.size": 2.4,
            "ytick.major.size": 0,
            "xtick.major.width": 0.65,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
        }
    )


def _legend(fig, items, **kwargs) -> None:
    handles = [Line2D([], [], label=lab, **STYLES[k]) for k, lab in items]
    opts = dict(
        fontsize=8.9,
        handletextpad=0.42,
        handlelength=2.0,
        columnspacing=1.15,
        borderaxespad=0,
        borderpad=0.05,
    )
    opts.update(kwargs)
    fig.legend(handles=handles, **opts)


def _grid(ax) -> None:
    ax.grid(axis="y", lw=0.65, color="#dce3e9")
    ax.tick_params(labelsize=8.65)


def _save(fig, out_dir: Path, name: str, png_path: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / f"{name}.pdf",
        metadata={"Creator": "DP-Mult figure scripts", "CreationDate": None},
    )
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_vision(runs: pd.DataFrame, out_dir: Path, png_path: Path | None = None) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.32, 3.32))
    fig.subplots_adjust(left=0.111, right=0.985, bottom=0.152, top=0.858, wspace=0.13, hspace=0.17)
    for i, model in enumerate(["resnet18", "vit_b16"]):
        for j, dataset in enumerate(["cifar10", "cifar100", "eurosat"]):
            ax = axes[i, j]
            d = runs[runs["task"] == f"{dataset}_{model}"].groupby("epsilon")
            assert len(d) == 6
            xs = d["epsilon_chi"].mean()
            for method, style, show_err in [
                ("fixed", "main", True),
                ("add", "add", True),
                ("laplace_l1", "lap", False),
                ("dlldp_adapt", "dl", False),
                ("clean", "clean", False),
            ]:
                y = d[method].mean()
                if show_err:
                    ax.errorbar(
                        xs,
                        y,
                        yerr=d[method].std(),
                        capsize=1.5,
                        elinewidth=0.75,
                        capthick=0.75,
                        **STYLES[style],
                    )
                else:
                    ax.plot(xs, y, **STYLES[style])
            ax.set_xscale("log")
            ax.set_ylim(0, 104)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xlim(0.52, 82)
            ax.set_xticks([1, 5, 20, 60], ["1", "5", "20", "60"])
            ax.xaxis.set_minor_locator(NullLocator())
            _grid(ax)
            ax.tick_params(labelleft=(j == 0), labelbottom=(i == 1))
            if i == 0:
                ax.set_title(
                    ["CIFAR-10", "CIFAR-100", "EuroSAT"][j],
                    fontsize=10.5,
                    weight="semibold",
                    pad=5,
                )
            if j == 0:
                ax.set_ylabel(["ResNet-18", "ViT-B/16"][i] + "\nAccuracy (%)", fontsize=9.4)
    _legend(
        fig,
        [
            ("main", "DP-Mult"),
            ("add", "Add-Gauss"),
            ("lap", "Laplace"),
            ("dl", "DL-LDP"),
            ("clean", "Clean"),
        ],
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.54, 0.992),
    )
    fig.text(0.55, 0.012, EPS_LBL, ha="center", va="bottom", fontsize=10)
    _save(fig, out_dir, "vision_final", png_path=png_path)


def plot_text(runs: pd.DataFrame, out_dir: Path, png_path: Path | None = None) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(6.32, 3.30))
    fig.subplots_adjust(left=0.108, right=0.988, bottom=0.155, top=0.855, wspace=0.14, hspace=0.30)
    grid_tasks = [
        [("ag12", "Tiny-12"), ("mini", "Mini-12"), ("cnn", "CNN-12"), ("agfull", "DAN")],
        [("imdb24", "Tiny-24"), ("imdbmini24", "Mini-24"), ("imdbcnn24", "CNN-24"),
         ("imdbfull", "DAN")],
    ]
    for i, row_specs in enumerate(grid_tasks):
        for j, (task_id, title) in enumerate(row_specs):
            ax = axes[i, j]
            d = runs[runs["task"] == task_id].groupby("epsilon")
            assert len(d) == 6
            xs = d["epsilon_chi"].mean()
            for method, style, show_err in [
                ("fixed", "main", True),
                ("add", "add", True),
                ("laplace_l1", "lap", False),
                ("dlldp_adapt", "dl", False),
                ("clean", "clean", False),
            ]:
                y = d[method].mean()
                if show_err:
                    ax.errorbar(
                        xs,
                        y,
                        yerr=d[method].std(),
                        capsize=1.35,
                        elinewidth=0.72,
                        capthick=0.72,
                        **dict(STYLES[style], ms=3.3 if style == "main" else 3.9),
                    )
                else:
                    ax.plot(xs, y, **dict(STYLES[style], ms=2.8))
            ax.set_xscale("log")
            ax.set_ylim(20 if i == 0 else 44, 96 if i == 0 else 89)
            ax.set_yticks([25, 50, 75, 95] if i == 0 else [50, 65, 80])
            ax.set_xlim(0.45, 115)
            ax.set_xticks([1, 5, 20, 80], ["1", "5", "20", "80"])
            ax.xaxis.set_minor_locator(NullLocator())
            _grid(ax)
            ax.tick_params(labelsize=8.0, labelleft=(j == 0), labelbottom=(i == 1))
            ax.set_title(title, fontsize=9.5, weight="semibold", pad=3.8)
            if j == 0:
                ax.set_ylabel(["AG News", "IMDb"][i] + "\nAccuracy (%)", fontsize=9.1)
    _legend(
        fig,
        [
            ("main", "DP-Mult"),
            ("add", "Add-Gauss"),
            ("lap", "Laplace"),
            ("dl", "DL-LDP"),
            ("clean", "Clean"),
        ],
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.54, 0.992),
    )
    fig.text(0.55, 0.014, EPS_LBL, ha="center", va="bottom", fontsize=10)
    _save(fig, out_dir, "text_final", png_path=png_path)


def plot_learning(
    runs: pd.DataFrame,
    history: pd.DataFrame,
    out_dir: Path,
    png_path: Path | None = None,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.32, 3.38), gridspec_kw={"height_ratios": [1, 0.82]})
    fig.subplots_adjust(top=0.862, bottom=0.188, left=0.096, right=0.987, hspace=0.54, wspace=0.27)
    panels = [
        ("cifar10_resnet18", "CIFAR-10", "ResNet-18"),
        ("eurosat_resnet18", "EuroSAT", "ResNet-18"),
        ("ag12", "AG News", "BERT-Tiny"),
    ]
    for j, (stage, task, model) in enumerate(panels):
        a, b = axes[:, j]
        lang = stage == "ag12"
        a.set_title(f"{task} / {model}", fontsize=9.95, weight="semibold", pad=5)
        for ax in (a, b):
            _grid(ax)
        for method, key in [("static_mult", "main"), ("add_gauss", "add"), ("no_noise", "clean")]:
            df = history[(history["data"] == task) & (history["method"] == method)].pivot(
                index="epoch", columns="seed", values="score"
            )
            x = df.index.to_numpy()
            mean = df.mean(axis=1).to_numpy()
            sd = df.std(axis=1).to_numpy()
            a.fill_between(x, mean - sd, mean + sd, lw=0, color=STYLES[key]["color"], alpha=0.20)
            a.plot(
                x,
                mean,
                **dict(STYLES[key], markevery=1 if lang else [0, 29, 59, 89, 119, 149]),
            )
        if j == 0:
            a.set_ylabel("Accuracy (%)", labelpad=3, fontsize=9.5)
        a.set_xticks([1, 2, 3, 4, 5, 6] if lang else [1, 50, 100, 150])
        a.set_xlabel("Epoch", labelpad=2)
        a.set_yticks([40, 60, 80, 100])
        a.set_ylim(25, 102)
        a.margins(x=0.025)

        d = runs[runs["task"] == stage]
        paired = d.pivot(index="epsilon", columns="seed", values="gain")
        echi = d.groupby("epsilon")["epsilon_chi"].mean().reindex(paired.index).to_numpy()
        x = np.arange(6)
        b.axhline(0, lw=1, color="#38495b")
        for seed in range(3):
            vec = paired[seed].to_numpy()
            b.scatter(
                x + (seed - 1) * 0.15,
                vec,
                s=11,
                facecolor="white",
                edgecolor=np.where(vec > 0, BLUE, ORANGE),
                lw=1,
                zorder=3,
            )
        b.hlines(paired.mean(axis=1), x - 0.30, x + 0.30, color="#132c46", lw=1.5, zorder=2)
        b.set_xlim(-0.5, 5.5)
        lbls = [f"{v:.1f}" for v in echi]
        b.set_xticks(x, lbls)
        b.tick_params(axis="x", labelsize=7.4 if lang else 7.75, labelrotation=0)
        b.set_ylim(-4, 31 if lang else 39)
        b.set_yticks([0, 10, 20, 30])
        grand_mean = paired.to_numpy().mean()
        b.text(
            0.97,
            0.94,
            f"Mean +{grand_mean:.2f} pp",
            transform=b.transAxes,
            ha="right",
            va="top",
            fontsize=7.9,
            color=BLUE,
            weight="semibold",
        )
        if j == 0:
            b.set_ylabel("Gain (pp)", labelpad=3)
        if j == 1:
            b.set_xlabel(EPS_LBL, labelpad=2.5)
    _legend(
        fig,
        [("main", "DP-Mult"), ("add", "Add-Gauss"), ("clean", "Clean")],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.535, 0.998),
        fontsize=9.25,
    )
    _save(fig, out_dir, "learning_final", png_path=png_path)


def _pm(series: pd.Series, *, signed: bool = False) -> str:
    assert len(series) == 3
    m, sd = series.mean(), series.std()
    fmt = f"{m:+.2f}" if signed else f"{m:.2f}"
    space = " " if signed else ""
    return f"${fmt}{space}\\pm {sd:.2f}$"


def _fmt_perturbed(vals: list[float]) -> list[str]:
    best_i = int(np.argmax(vals))
    return [rf"\textbf{{{v:.2f}}}" if i == best_i else f"{v:.2f}" for i, v in enumerate(vals)]


def write_tables(runs: pd.DataFrame, trec: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = runs.groupby(["task", "epsilon"])

    rep_blocks = [
        [
            ("cifar10_resnet18", "CIFAR-10 / ResNet-18"),
            ("cifar100_resnet18", "CIFAR-100 / ResNet-18"),
            ("eurosat_resnet18", "EuroSAT / ResNet-18"),
            ("cifar10_vit_b16", "CIFAR-10 / ViT-B/16"),
            ("cifar100_vit_b16", "CIFAR-100 / ViT-B/16"),
            ("eurosat_vit_b16", "EuroSAT / ViT-B/16"),
        ],
        [
            ("ag12", "AG News / Tiny-12"),
            ("mini", "AG News / Mini-12"),
            ("cnn", "AG News / CNN-12"),
            ("agfull", "AG News / DAN"),
        ],
        [
            ("imdb24", "IMDb / Tiny-24"),
            ("imdbmini24", "IMDb / Mini-24"),
            ("imdbcnn24", "IMDb / CNN-24"),
            ("imdbfull", "IMDb / DAN"),
        ],
    ]
    rep_lines = []
    for b_idx, items in enumerate(rep_blocks):
        if b_idx > 0:
            rep_lines.append(r"\midrule")
        for task_id, label in items:
            g = groups.get_group((task_id, 1000))
            echi_s = (
                f"{g['epsilon_chi'].mean():.1f}"
                if g["modality"].iloc[0] == "vision"
                else f"{g['epsilon_chi'].mean():.2f}"
            )
            pvals = [
                g["add"].mean(),
                g["laplace_l1"].mean(),
                g["dlldp_adapt"].mean(),
                g["fixed"].mean(),
            ]
            rep_lines.append(
                " & ".join(
                    [
                        label,
                        echi_s,
                        f"{g['clean'].mean():.2f}",
                        *_fmt_perturbed(pvals),
                        _pm(g["gain"], signed=True),
                    ]
                )
                + r" \\"
            )
    (out_dir / "rep_comparison_rows.tex").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    trec = trec.copy()
    trec["exact"] = 100.0 * trec["complete"] / trec["records"]
    rec_groups = trec[trec["epsilon"] == 1000].groupby(["method", "paired_n"])
    rec_rows = []
    for method, title in [
        ("direct", "Direct decoding"),
        ("white_full", "Whitening"),
        ("ot_full", "Distribution matching"),
    ]:
        rec_rows.append([title, _pm(rec_groups.get_group((method, 0))["exact"])])
    for row, k in zip(rec_rows, [128, 512, 1024]):
        row.extend([f"{k:,}", _pm(rec_groups.get_group(("ridge", k))["exact"])])
    (out_dir / "recoveryrows.tex").write_text(
        "".join(" & ".join(row) + " \\\\\n" for row in rec_rows), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results_paper")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "paper_figures")
    parser.add_argument(
        "--readme-pngs",
        action="store_true",
        help="Also save PNG previews into figures/ for README display",
    )
    args = parser.parse_args(argv)

    configure_style()
    runs = pd.read_csv(args.data_dir / "classification.csv")
    runs["gain"] = runs["fixed"] - runs["add"]
    history = pd.read_csv(args.data_dir / "learning.csv")
    trec = pd.read_csv(args.data_dir / "text_recovery.csv")

    png_vision = ROOT / "figures" / "vision_accuracy.png" if args.readme_pngs else None
    png_text = ROOT / "figures" / "text_accuracy.png" if args.readme_pngs else None
    png_learn = ROOT / "figures" / "learning_and_gains.png" if args.readme_pngs else None

    plot_vision(runs, args.out_dir, png_path=png_vision)
    plot_text(runs, args.out_dir, png_path=png_text)
    plot_learning(runs, history, args.out_dir, png_path=png_learn)
    write_tables(runs, trec, args.out_dir)
    print(f"Generated figures and LaTeX tables in {args.out_dir}")


if __name__ == "__main__":
    main()
