"""Draw the talk and poster figures from the final notebook's own variables.

Inputs: presentation/build/figure_data.pkl, written by export_figure_data.py (a copy of the final
notebook, executed unchanged). The test results figure uses the numbers printed in the notebook's
section 5 table (cells 96 and 97), copied below with the cell they come from.

Every figure is drawn twice, as vector PDF:
  presentation/figures/talk_*.pdf    sized for a 16 cm wide beamer slide (text >= 9 pt there,
                                     which is about 20 pt on a 34 cm PowerPoint slide)
  presentation/figures/poster_*.pdf  sized for the A1 poster page (25 pt there = 12.5 pt on A3)

Run from the repository root:  .venv/bin/python presentation/scripts/make_figures.py
"""
import pickle
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "presentation" / "build" / "figure_data.pkl"
OUT = ROOT / "presentation" / "figures"

# The course palette (talk template: teamcolor RGB 31,78,121 and orange 230,126,34), stepped to
# pass the colour-blind checks of the dataviz validator: all pairs >= 10 Delta E under CVD.
BLUE, ORANGE, TEAL = "#2F6FB0", "#E67E22", "#0F9D8A"
GREY, LIGHT = "#9A9A9A", "#D2D2D2"
BOX = dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85)   # behind labels over points
INK, INK2 = "#23373B", "#5E6B6E"      # metropolis text colour, and a secondary ink

# Latin Modern Sans: the font metropolis uses when compiled here, so figures match the slides
for f in (Path.home() / ".cache" / "tectonic").rglob("lmsans10-*.otf"):
    font_manager.fontManager.addfont(str(f))
FONT = "Latin Modern Sans" if any("Latin Modern Sans" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"

SIZES = {   # (font size in pt, line width, marker size) per medium
    "talk": dict(fs=9, lw=1.1, ms=5.5),
    "poster": dict(fs=26.5, lw=3.0, ms=16),
}


def style(medium):
    s = SIZES[medium]
    plt.rcParams.update({
        "font.family": FONT, "font.size": s["fs"], "axes.labelsize": s["fs"], "axes.titlesize": s["fs"] * 1.05,
        "xtick.labelsize": s["fs"] * 0.92, "ytick.labelsize": s["fs"] * 0.92, "legend.fontsize": s["fs"] * 0.9,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": LIGHT, "axes.linewidth": s["lw"] * 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#ECECEC",
        "grid.linewidth": s["lw"] * 0.5, "axes.axisbelow": True, "axes.titleweight": "bold",
        "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
    })
    return s


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- 1. the label: how much signings play
def label_hist(d, medium, size):
    """Histogram of the playing-time share in the most recent season (test season, n = 525)."""
    s = style(medium)
    test = d["data"].query("split == 'test'")
    fig, ax = plt.subplots(figsize=size)
    ax.hist(test.y, bins=20, range=(0, 1), color=BLUE, edgecolor="white", linewidth=s["lw"])
    ax.set_xlabel("playing-time share in the 12 months after the transfer")
    ax.set_ylabel("transfers")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0\nnever played", "0.25", "0.5", "0.75", "1\nevery minute"])
    ax.grid(axis="x", visible=False)
    ax.set_title(f"transfers after 2022/23 (n = {len(test)})", loc="left", fontweight="normal", color=INK2)
    save(fig, f"{medium}_label_hist")


# ---------------------------------------------------------------- 2. data and the time-based split
def split_bars(d, medium, size):
    """Transfers per season, coloured by the split each season belongs to."""
    s = style(medium)
    data = d["data"]
    counts = data.groupby("feature_season").agg(n=("y", "size"), split=("split", "first"))
    colour = {"train": BLUE, "val": ORANGE, "test": TEAL}
    fig, ax = plt.subplots(figsize=size)
    ax.bar(counts.index, counts.n, color=[colour[x] for x in counts.split], width=0.82)
    ax.set_xticks(counts.index)
    ax.set_xticklabels([f"{y % 100:02d}/{(y + 1) % 100:02d}" for y in counts.index], rotation=45)
    ax.set_xlabel("season before the transfer")
    ax.set_ylabel("transfers")
    ax.grid(axis="x", visible=False)
    sizes = data.split.value_counts()
    ax.text(counts.index[counts.split == "train"].values.mean(), counts.n.max() * 0.72,
            f"train: {sizes['train']:,}", ha="center", color=INK, fontweight="bold")
    for split, label in [("val", "validation"), ("test", "test")]:
        x = counts.index[counts.split == split][0]
        if medium == "talk":   # inside the bar, vertical
            ax.text(x, counts.loc[x, "n"] * 0.5, f"{label}: {sizes[split]:,}", rotation=90,
                    ha="center", va="center", color="white", fontweight="bold")
        else:                  # above the bar
            ax.text(x, counts.loc[x, "n"] + counts.n.max() * 0.03, f"{'val' if split == 'val' else 'test'}\n{sizes[split]:,}",
                    ha="center", va="bottom", color=INK, fontweight="bold", linespacing=1.0)
    ax.set_ylim(0, counts.n.max() * (1.05 if medium == "talk" else 1.45))
    save(fig, f"{medium}_split_bars")


# ---------------------------------------------------------------- 3. test results
# Copied from the final notebook, section 5 (cell 96: test MSE with 95% CI; cell 97: Spearman on
# the whole test season with 95% CI). These are the one final test evaluation (decision D33).
RESULTS = [  # label, group, test MSE, CI low, CI high, Spearman, CI low, CI high
    ("predict the training mean", "base", 0.0741, 0.0679, 0.0804, None, None, None),
    ("recent-seasons mean (score to beat)", "base", 0.0719, 0.0661, 0.0778, None, None, None),
    ("plays as much as last year", "base", None, None, None, 0.218, 0.138, 0.300),
    ("linear, player features", "player", 0.0696, 0.0633, 0.0761, 0.254, 0.170, 0.333),
    ("network, player features", "player", 0.0701, 0.0638, 0.0766, 0.268, 0.184, 0.350),
    ("linear, + club features", "club", 0.0642, 0.0576, 0.0710, 0.350, 0.276, 0.425),
    ("our network, + club features", "ours", 0.0628, 0.0567, 0.0691, 0.361, 0.281, 0.436),
]
SCORE_TO_BEAT = 0.0719


def test_results(medium, size):
    s = style(medium)
    colour = {"base": GREY, "player": GREY, "club": BLUE, "ours": BLUE}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=size, sharey=True, gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.17))
    ys = np.arange(len(RESULTS))[::-1]
    for y, (label, g, mse, lo, hi, rho, rlo, rhi) in zip(ys, RESULTS):
        big = g == "ours"
        kw = dict(color=colour[g], ms=s["ms"] * (1.25 if big else 1), lw=s["lw"] * (1.6 if big else 1.1),
                  marker="o" if g in ("club", "ours") else "o", mfc=colour[g] if g != "club" else "white",
                  mew=s["lw"] * 1.2)
        weight = "bold" if big else "normal"
        if mse is not None:
            a1.plot([lo, hi], [y, y], color=kw["color"], lw=kw["lw"], solid_capstyle="round")
            a1.plot(mse, y, marker=kw["marker"], ms=kw["ms"], color=kw["color"], mfc=kw["mfc"], mew=kw["mew"])
            a1.text(hi + 0.0006, y, f"{mse:.4f}", va="center", fontweight=weight, color=INK, bbox=BOX)
        if rho is not None:
            a2.plot([rlo, rhi], [y, y], color=kw["color"], lw=kw["lw"], solid_capstyle="round")
            a2.plot(rho, y, marker=kw["marker"], ms=kw["ms"], color=kw["color"], mfc=kw["mfc"], mew=kw["mew"])
            a2.text(rhi + 0.012, y, f"{rho:.3f}", va="center", fontweight=weight, color=INK)
    a1.axvline(SCORE_TO_BEAT, color=ORANGE, lw=s["lw"], zorder=0)
    a1.set_yticks(ys)
    a1.set_yticklabels([r[0] for r in RESULTS])
    for t, r in zip(a1.get_yticklabels(), RESULTS):
        if r[1] == "ours":
            t.set_fontweight("bold")
            t.set_color(INK)
    a1.set_xlim(0.0545, 0.0875)
    a1.set_xticks([0.06, 0.07, 0.08])
    a1.set_xlabel("test MSE\n(lower = better)")
    a2.set_xlim(0, 0.55)
    a2.set_xticks([0, 0.2, 0.4])
    a2.set_xlabel("Spearman, whole season\n(higher = better)")
    a1.set_ylim(-0.6, len(RESULTS) - 0.1)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    save(fig, f"{medium}_test_results")


# ---------------------------------------------------------------- 4. the Chelsea example
def chelsea(d, medium, size, label_all=True):
    s = style(medium)
    scout, club = d["scout"], d["club_name"]
    top10 = scout[scout["rank"] <= 10]
    signed = scout[scout.actual_to_club_id == scout.to_club_id]
    moved = top10[top10.actual_to_club_name.notna()]
    fig, ax = plt.subplots(figsize=size)
    rest = scout.drop(top10.index.union(signed.index))
    ax.scatter(rest.dest_pos_mv_rank, rest.pred, s=s["ms"] ** 2 * 0.45, color=LIGHT, edgecolor="none",
               label=f"the other candidates (of {len(scout)})")
    ax.scatter(top10.dest_pos_mv_rank, top10.pred, s=s["ms"] ** 2 * 0.8, color=BLUE, edgecolor="white",
               linewidth=s["lw"] * 0.5, zorder=3, label="model's top 10")
    ax.scatter(signed.dest_pos_mv_rank, signed.pred, s=s["ms"] ** 2 * 0.8, color=ORANGE, edgecolor="white",
               linewidth=s["lw"] * 0.5, zorder=4, label=f"really signed by {club.replace(' FC', '')}")
    # label positions (data coordinates), chosen to sit in empty parts of the plot
    where = {"Koulibaly": (0.10, 0.47), "Badiashile": (0.27, 0.035), "Fofana": (0.62, 0.17)}
    for _, r in signed.iterrows():   # predicted vs what he really played at Chelsea
        name = r.player_name.split()[-1]
        ax.annotate(f"{name}, signed by {club.replace(' FC', '')}\npredicted {r.pred:.2f}, played {r.actual_y:.2f}",
                    (r.dest_pos_mv_rank, r.pred), xytext=where.get(name, (0.6, 0.1)),
                    color=INK, fontsize=s["fs"] * 0.9, bbox=BOX, linespacing=1.1,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=s["lw"] * 0.6))
    for _, r in moved.iterrows():    # the only top-10 player who moved in that window
        ax.annotate(f"{r.player_name}: the only top-10 player who moved\n"
                    f"(to {r.actual_to_club_name}, played {r.actual_y:.2f})",
                    (r.dest_pos_mv_rank, r.pred), xytext=(0.0, 0.775), color=INK, fontsize=s["fs"] * 0.9,
                    bbox=BOX, ha="left", linespacing=1.1,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=s["lw"] * 0.6))
    ax.set_xlabel(f"value rank among {club.replace(' FC', '')}'s defenders (1 = worth more than all)")
    ax.set_ylabel("predicted playing-time share")
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(0, 0.88)
    ax.text(0.99, 0.725, "model's top 10", color=INK, fontweight="bold", ha="right", va="bottom",
            fontsize=s["fs"] * 0.9)
    ax.set_title(f"each dot: one of {len(scout)} candidate centre-backs", loc="left",
                 fontweight="normal", color=INK2, fontsize=s["fs"] * 0.9)
    save(fig, f"{medium}_chelsea")


# ---------------------------------------------------------------- 5. data-size curve (poster)
def data_size(d, medium, size):
    """Validation MSE against training rows for the player-only models: flat, so more rows of the
    same information don't help (notebook 4.2)."""
    s = style(medium)
    g = d["size_curve"].groupby("rows")
    fig, ax = plt.subplots(figsize=size)
    for m, c, lab in [("M1", GREY, "linear, player features"), ("R0", BLUE, "network, player features")]:
        mean, sd = g[f"{m} val"].mean(), g[f"{m} val"].std()
        ax.errorbar(mean.index, mean, yerr=sd, color=c, marker="o", ms=s["ms"] * 0.8, lw=s["lw"],
                    capsize=0, elinewidth=s["lw"] * 0.7, label=lab)
    const = g["const val"].mean()
    ax.plot(const.index, const, color=ORANGE, lw=s["lw"], label="predict the training mean")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(d["SIZES"])
    ax.set_xticklabels([f"{x:,}" for x in d["SIZES"]])
    ax.set_xlabel("training transfers (log scale)")
    ax.set_ylabel("validation MSE")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"{medium}_data_size")


def main():
    OUT.mkdir(exist_ok=True)
    d = pickle.load(open(DATA, "rb"))
    print("font:", FONT)
    # talk (beamer slide: 16 cm x 9 cm). Drawn at the size they are shown, included without
    # scaling, so their text stays at 9 pt
    label_hist(d, "talk", (2.75, 1.85))
    split_bars(d, "talk", (2.75, 2.0))
    test_results("talk", (4.1, 1.9))
    chelsea(d, "talk", (3.3, 2.25))
    # poster (A1 page: blocks about 26 cm (half) and 54 cm (full) wide)
    split_bars(d, "poster", (8.4, 2.35))
    test_results("poster", (10.4, 3.9))


if __name__ == "__main__":
    main()
