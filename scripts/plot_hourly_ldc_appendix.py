"""
Appendix figures: hourly versions of the load-duration curves.

The main-text case-study LDCs (Herøya, Gromstul, Bamble) are plotted from
daily-mean loading for readability; the corridor-congestion LDCs are already
hourly. This script regenerates ALL of them on an hourly basis, in the exact
same style, into a separate folder for use in an appendix. The main-text
figures are NOT touched.

The only difference from the original functions in PyPSA_results.py is that the
per-line loading is sorted hourly (no `.resample('1D').mean()` before sorting).

Run:
    ~/miniforge3/envs/py313/bin/python scripts/plot_hourly_ldc_appendix.py
"""

import sys
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.argv = ['plot_hourly_ldc_appendix']  # keep PyPSA_results' argparse inert on import
sys.path.insert(0, str(Path(__file__).resolve().parent))

import PyPSA_results as P  # noqa: E402

# Single, clearly-named output folder (kept separate from the main figures).
OUT_DIR = P.BASE_DIR / "results" / "hourly_ldc_appendix"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Case study — Rød–Gromstul cable (hourly)
# ---------------------------------------------------------------------------

def gromstul_hourly(grid_label, results_dir):
    snom_series = P._load_line_snom(results_dir)
    if P.GROMSTUL_CABLE not in snom_series.index:
        print(f"  [skip] {P.GROMSTUL_CABLE} not in network_lines")
        return
    snom = snom_series[P.GROMSTUL_CABLE]

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for key, label in P.SCENARIOS.items():
        if key == '1_base':            # base = upstream hydro transit, omitted (as original)
            continue
        flows = P._load_line_flows(results_dir, key)
        if flows is None or P.GROMSTUL_CABLE not in flows.columns:
            continue
        hourly = 100 * flows[P.GROMSTUL_CABLE].abs() / snom
        loading = hourly.sort_values(ascending=False)          # hourly (no daily mean)
        x_pct = np.linspace(0, 100, len(loading))
        ax.plot(x_pct, loading.values,
                color=P.SCENARIO_COLORS.get(key, '#444'),
                linewidth=2.5, label=label)

    ax.axhline(100, color='#888', linestyle='--', linewidth=0.8)
    ax.set_xlabel('Fraction of year (%)')
    ax.set_ylabel('Loading (%)')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.set_title(f'Rød–Gromstul 132 kV path ({grid_label} grid)')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(fontsize=9, frameon=True, framealpha=0.9,
              edgecolor='#CCCCCC', loc='best')
    fig.tight_layout()
    out_path = OUT_DIR / f"gromstul_duration_curve_{grid_label}.png"
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved → {out_path.relative_to(P.BASE_DIR)}")


# ---------------------------------------------------------------------------
# Case study — Herøya peninsula cable(s) (hourly)
# ---------------------------------------------------------------------------

def heroya_hourly(grid_label, results_dir):
    hv_label = '420' if grid_label == 'future' else '300'
    snom_series = P._load_line_snom(results_dir)
    for cable_name, slug, title_template in P.HEROYA_DURATION_CABLES:
        title_label = title_template.format(hv=hv_label)
        if cable_name not in snom_series.index:
            print(f"  [skip] {cable_name} not in network_lines")
            continue
        snom = snom_series[cable_name]

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        for key, label in P.SCENARIOS.items():
            flows = P._load_line_flows(results_dir, key)
            if flows is None or cable_name not in flows.columns:
                continue
            hourly = 100 * flows[cable_name].abs() / snom
            loading = hourly.sort_values(ascending=False)      # hourly (no daily mean)
            x_pct = np.linspace(0, 100, len(loading))
            ax.plot(x_pct, loading.values,
                    color=P.SCENARIO_COLORS.get(key, '#444'),
                    linewidth=2.5, label=label)

        ax.axhline(100, color='#888', linestyle='--', linewidth=0.8)
        ax.set_xlabel('Fraction of year (%)')
        ax.set_ylabel('Loading (%)')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 105)
        ax.set_title(f'{title_label} ({grid_label} grid)')
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(fontsize=9, frameon=True, framealpha=0.9,
                  edgecolor='#CCCCCC', loc='best')
        fig.tight_layout()
        out_path = OUT_DIR / f"heroya_duration_{slug}_{grid_label}.png"
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved → {out_path.relative_to(P.BASE_DIR)}")


# ---------------------------------------------------------------------------
# Case study — Bamble-area cables (hourly)
# ---------------------------------------------------------------------------

def bamble_hourly(grid_label, results_dir):
    snom_series = P._load_line_snom(results_dir)
    for cable_name, slug, title_label in P.BAMBLE_DURATION_CABLES:
        if cable_name not in snom_series.index:
            print(f"  [skip] {cable_name} not in network_lines")
            continue
        snom = snom_series[cable_name]

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        for key, label in P.SCENARIOS.items():
            flows = P._load_line_flows(results_dir, key)
            if flows is None or cable_name not in flows.columns:
                continue
            hourly = 100 * flows[cable_name].abs() / snom
            loading = hourly.sort_values(ascending=False)      # hourly (no daily mean)
            x_pct = np.linspace(0, 100, len(loading))
            ax.plot(x_pct, loading.values,
                    color=P.SCENARIO_COLORS.get(key, '#444'),
                    linewidth=2.5, label=label)

        ax.axhline(100, color='#888', linestyle='--', linewidth=0.8)
        ax.set_xlabel('Fraction of year (%)')
        ax.set_ylabel('Loading (%)')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 105)
        ax.set_title(f'{title_label} ({grid_label} grid)')
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(fontsize=9, frameon=True, framealpha=0.9,
                  edgecolor='#CCCCCC', loc='best')
        fig.tight_layout()
        out_path = OUT_DIR / f"bamble_duration_{slug}_{grid_label}.png"
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved → {out_path.relative_to(P.BASE_DIR)}")


# ---------------------------------------------------------------------------
# Transmission corridor LDC with bands (already hourly; reproduced here so the
# appendix folder holds the complete set in identical style).
# ---------------------------------------------------------------------------

def corridor_ldc_hourly(grid_label, results_dir):
    corridors = P.TELEMARK_CORRIDORS[grid_label]
    loading_by_scen = {}
    for key in P.SCENARIOS:
        lp = P._loading_pct(results_dir, key)
        if lp is not None:
            loading_by_scen[key] = lp

    items = []
    for cname, (clines, _tier) in corridors.items():
        cong = P._corridor_congestion_pct(results_dir, clines)
        worst = max(cong.values()) if cong else 0.0
        if worst < P.CORRIDOR_CONGESTED_MIN_PCT:
            continue
        items.append((cname, clines, worst))
    items.sort(key=lambda t: t[2], reverse=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    palette = plt.get_cmap('tab10')

    for i, (cname, clines, _worst) in enumerate(items):
        scen_ldcs = []
        for lp in loading_by_scen.values():
            cols = [l for l in clines if l in lp.columns]
            if not cols:
                continue
            corridor_load = lp[cols].max(axis=1).values
            scen_ldcs.append(np.sort(corridor_load)[::-1])     # hourly
        if not scen_ldcs:
            continue
        stack = np.vstack(scen_ldcs)
        mean_ldc = stack.mean(axis=0)
        min_ldc = stack.min(axis=0)
        max_ldc = stack.max(axis=0)
        x = np.linspace(0, 100, len(mean_ldc))
        color = palette(i % 10)
        clean_name = re.sub(r'\s*\([^)]*\)', '', cname).strip()
        ax.fill_between(x, min_ldc, max_ldc, color=color, alpha=0.16,
                        linewidth=0, zorder=2)
        ax.plot(x, mean_ldc, color=color, linewidth=2.0, zorder=3,
                label=clean_name)

    ax.axhline(90, color='#888888', linestyle='--', linewidth=1.0, zorder=1)
    ax.text(99.5, 91.0, '90 % threshold', ha='right', va='bottom',
            fontsize=8, color='#666666')
    ax.set_xlabel('Fraction of year (%)', fontsize=10)
    ax.set_ylabel('Corridor loading (%)', fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.tick_params(labelsize=9)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_title(
        f'Congested corridor load duration curves — {grid_label} grid',
        fontsize=12, fontweight='bold', pad=8)
    ax.legend(loc='best', fontsize=8, frameon=True, framealpha=0.95,
              edgecolor='#CCCCCC', handletextpad=0.6, labelspacing=0.35,
              title='Corridor', title_fontsize=8.5)
    fig.tight_layout()
    out_path = OUT_DIR / f"corridor_ldc_{grid_label}.png"
    fig.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved → {out_path.relative_to(P.BASE_DIR)}  ({len(items)} corridors)")


def main():
    for grid_label, results_dir in P.GRIDS.items():
        print(f"\n=== {grid_label} grid (hourly LDCs) ===")
        heroya_hourly(grid_label, results_dir)
        gromstul_hourly(grid_label, results_dir)
        bamble_hourly(grid_label, results_dir)
        corridor_ldc_hourly(grid_label, results_dir)
    print(f"\nAll hourly LDCs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
