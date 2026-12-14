"""Draw the tier ladder: each bot's head-to-head win rate against the tier below it, with 95% CIs.

Run:  python examples/make_tier_ladder_chart.py

Writes results/tier_ladder.png. The numbers are copied from the official,
pre-registered tier tests (the raw JSON is not committed); each row names
the write-up it comes from, so a change there must be copied here by hand.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tier_ladder.png"

# (winner, loser, bb/100, CI low, CI high, hands, source)
TIERS = [
    ("Equity bot", "Pot-odds bot", 266.8, 237.8, 295.8, 20_000, "results/phase4.md"),
    ("Bayesian bot", "Equity bot", 61.0, 48.4, 73.5, 75_000, "results/phase5.md"),
    ("CFR bot", "Bayesian bot", 68.2, 58.0, 78.3, 80_000, "results/phase6.md"),
]

SERIES = "#257de0"          # one series: categorical slot 1
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": TEXT})
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # barh draws index 0 at the bottom; reverse so the first tier test is the top row.
    rows = list(reversed(TIERS))
    ys = range(len(rows))
    for y, (win, lose, mean, lo, hi, hands, _src) in zip(ys, rows):
        ax.barh(y, mean, height=0.5, color=SERIES, zorder=2)
        ax.plot([lo, hi], [y, y], color=TEXT, lw=2, zorder=3, solid_capstyle="butt")
        for x in (lo, hi):
            ax.plot([x, x], [y - 0.09, y + 0.09], color=TEXT, lw=2, zorder=3)
        ax.text(hi + 6, y, f"+{mean:.0f}  [+{lo:.0f}, +{hi:.0f}]", va="center", ha="left",
                fontsize=13, color=TEXT, fontweight="bold")
        ax.text(hi + 6, y - 0.24, f"{hands:,} hands", va="center", ha="left", fontsize=11, color=TEXT_2)

    ax.set_yticks(list(ys))
    ax.set_yticklabels([f"{w}\nvs {l}" for w, l, *_ in rows], fontsize=13, color=TEXT)
    ax.set_xlim(0, 400)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Win rate of the newer bot, big blinds per 100 hands (bars: estimate, lines: 95% CI)",
                  fontsize=12, color=TEXT_2, labelpad=10)
    ax.xaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.tick_params(axis="x", colors=TEXT_2, labelsize=11, length=0)
    ax.tick_params(axis="y", length=0, pad=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.axvline(0, color=TEXT_2, lw=1, zorder=1)

    fig.text(0.02, 0.95, "NutsFinder: each poker bot beats the one before it", fontsize=20,
             fontweight="bold", color=TEXT, ha="left", va="top")
    fig.text(0.02, 0.885, "Heads-up No-Limit Hold'em. Each test run once on a fresh seed fixed in advance; the last two were pre-registered.",
             fontsize=12.5, color=TEXT_2, ha="left", va="top")
    fig.text(0.02, 0.025, "Each row is a separate match, so the rows are not added together. "
             "Source: github.com/weijun-t/NutsFinder, results/phase4-6.md",
             fontsize=10, color=TEXT_2, ha="left", va="bottom")

    fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.17)
    fig.savefig(OUT, facecolor=SURFACE)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
