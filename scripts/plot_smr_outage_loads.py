# -*- coding: utf-8 -*-
"""
Methodology figure — local load served by each co-located SMR and the
staggered maintenance-outage windows (Scenario 3).
==================================================================

Scenario 3 places three 300 MW SMRs next to the three large Grenland demand
centres and staggers their 25-day refuelling outages so only one unit is ever
offline at a time. Each window is placed at the lowest-load period of the
demand that unit primarily serves:

  - Herøya SMR (Porsgrunn industry)  -> Porsgrunn industry annual minimum
  - Bamble SMR (Bamble industry)     -> Bamble industry annual minimum
  - Datacenter SMR (Gromstul)        -> datacenter load is flat, so the window
                                        follows the lowest *non-overlapping*
                                        total-region load period instead.

This script draws the three local hourly loads on a single axis, overlays the
total regional load as a faint reference (justifying the datacenter window),
and shades each SMR's outage window in its matching colour.

Reads:  scenarios/3_colocated_smr/{loads-p_set,snapshots}.csv
Output: results/plots/smr_staggered_outages.png
Run:    ~/miniforge3/envs/py313/bin/python scripts/plot_smr_outage_loads.py

Author: Daniel James Whiting
Date:   2026
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

sys.path.insert(0, str(Path(__file__).resolve().parent))
from TelemarkScenarios import (                       # noqa: E402
    SMR_OUTAGE_HEROYA, SMR_OUTAGE_DATACENTER, SMR_OUTAGE_BAMBLE,
)

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
SCEN_DIR = BASE_DIR / "scenarios" / "3_colocated_smr"
OUT_DIR = BASE_DIR / "results" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Per-SMR colours (load line + matching outage band).
PORS_COLOR   = "#1565C0"   # Herøya SMR  — Porsgrunn industry
DC_COLOR     = "#E8820C"   # Datacenter SMR — Gromstul (constant load)
BAMBLE_COLOR = "#2E7D32"   # Bamble SMR  — Bamble industry
TOTAL_COLOR  = "#9AA0A6"   # total regional load (faint reference)


def load_scenario_loads():
    """Return the scenario-3 hourly load DataFrame indexed by timestamp."""
    idx = pd.to_datetime(pd.read_csv(SCEN_DIR / "snapshots.csv")["snapshot"])
    df = pd.read_csv(SCEN_DIR / "loads-p_set.csv", index_col=0)
    df.index = idx
    return df


def split_local_loads(df):
    """Split into the three SMR-local loads plus the total regional load."""
    pors_cols = [c for c in df.columns if "_Porsgrunn_" in c and "_industry_" in c]
    bamb_cols = [c for c in df.columns if "_Bamble_" in c and "_industry_" in c]
    return {
        "porsgrunn": df[pors_cols].sum(axis=1),
        "bamble":    df[bamb_cols].sum(axis=1),
        "datacenter": df["LOAD_Datacenter_Google"],
        "total":     df.sum(axis=1),
    }


def _band(ax, window, color, label, y_frac=0.985):
    """Shade an outage window and label it near the top of the axis.

    y_frac lets adjacent windows stagger their labels vertically so the text
    of back-to-back outages (Gromstul/Herøya) does not collide.
    """
    start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    ax.axvspan(start, end, color=color, alpha=0.16, lw=0, zorder=1)
    ax.axvline(start, color=color, alpha=0.45, lw=0.8, zorder=1)
    ax.axvline(end,   color=color, alpha=0.45, lw=0.8, zorder=1)
    mid = start + (end - start) / 2
    ax.annotate(
        label, xy=(mid, y_frac), xycoords=("data", "axes fraction"),
        ha="center", va="top", fontsize=7.5, color=color, fontweight="bold",
    )


def plot(out_path):
    df = load_scenario_loads()
    s = split_local_loads(df)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))

    # Pure hourly load series. Thin translucent lines keep the seasonal shape
    # legible; thick proxy handles are built for the legend below.
    series = [
        ("total",      TOTAL_COLOR,  "Total regional load",               0.70, 2),
        ("porsgrunn",  PORS_COLOR,   "Porsgrunn industry  (Herøya SMR)",  0.85, 4),
        ("datacenter", DC_COLOR,     "Datacenter  (Gromstul SMR)",        0.95, 4),
        ("bamble",     BAMBLE_COLOR, "Bamble industry  (Rønningen SMR)",  0.85, 4),
    ]
    legend_handles = []
    for key, color, name, alpha, z in series:
        ax.plot(s[key].index, s[key].values,
                color=color, lw=0.55, alpha=alpha, zorder=z)
        legend_handles.append(
            mlines.Line2D([], [], color=color, lw=2.2, label=name))

    # Staggered outage windows.
    _band(ax, SMR_OUTAGE_DATACENTER, DC_COLOR,     "Gromstul SMR\noutage", y_frac=0.86)
    _band(ax, SMR_OUTAGE_HEROYA,     PORS_COLOR,   "Herøya SMR\noutage",   y_frac=0.985)
    _band(ax, SMR_OUTAGE_BAMBLE,     BAMBLE_COLOR, "Rønningen SMR\noutage", y_frac=0.985)

    ax.set_ylabel("Load (MW)", fontsize=10)
    ax.set_ylim(0, s["total"].max() * 1.12)
    ax.set_xlim(df.index.min(), df.index.max())
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(labelsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title(
        "Local load and staggered SMR outages",
        fontsize=12, fontweight="bold", pad=8)

    # Legend: thick line proxies + a single outage-window swatch.
    legend_handles.append(mpatches.Patch(facecolor="#999999", alpha=0.25,
                                         label="25-day outage window"))
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.5,
              frameon=True, framealpha=0.95, edgecolor="#CCCCCC",
              ncol=1, labelspacing=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved → {out_path.relative_to(BASE_DIR)}")


def main():
    print("=" * 60)
    print("SMR STAGGERED-OUTAGE LOCAL-LOAD FIGURE")
    print("=" * 60)
    plot(OUT_DIR / "smr_staggered_outages.png")


if __name__ == "__main__":
    main()
