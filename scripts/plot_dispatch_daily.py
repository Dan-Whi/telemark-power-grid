# -*- coding: utf-8 -*-
"""
Daily-mean dispatch stacked-area plots — same styling as the weekly-mean
dispatch figures in PyPSA_results.write_dispatch_plots, but resampled to
daily means and written to a separate folder.

Output: results/thesis/dispatch_daily/dispatch_<scenario>.png
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from PyPSA_results import (
    BASE_DIR, SCENARIOS, GRIDS,
    DISPATCH_COLORS, DISPATCH_LABELS,
    _load_hourly,
)


def write_dispatch_plots_daily(results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "dispatch_daily"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Daily-mean dispatch plots ===")

    # First pass: resample hourly → daily mean per scenario.
    daily_per_scen = {}
    for key in SCENARIOS:
        df = _load_hourly(results_dir, key)
        if df is None:
            print(f"  [skip] {key}: no hourly CSV")
            continue
        raw = df[['total_demand_mw', 'solar_mw', 'nuclear_mw',
                  'hydro_mw', 'net_external_mw']].copy()
        raw['import_mw'] = raw['net_external_mw'].clip(lower=0)
        daily_per_scen[key] = raw.resample('1D').mean()

    # Common y-axis upper bound across all scenarios.
    stack_cols = ['nuclear_mw', 'solar_mw', 'hydro_mw', 'import_mw']
    global_max = max(
        max(d[stack_cols].sum(axis=1).max(), d['total_demand_mw'].max())
        for d in daily_per_scen.values()
    )
    y_top = global_max * 1.05

    for key, d in daily_per_scen.items():
        label = SCENARIOS[key]
        x = d.index.to_numpy()

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.stackplot(
            x,
            d['nuclear_mw'], d['solar_mw'], d['hydro_mw'], d['import_mw'],
            colors=[DISPATCH_COLORS['nuclear'], DISPATCH_COLORS['solar'],
                    DISPATCH_COLORS['hydro'], DISPATCH_COLORS['import']],
            labels=[DISPATCH_LABELS['nuclear'], DISPATCH_LABELS['solar'],
                    DISPATCH_LABELS['hydro'], DISPATCH_LABELS['import']],
        )
        ax.plot(x, d['total_demand_mw'], color=DISPATCH_COLORS['demand'],
                linewidth=1.0, label='Demand')
        ax.set_ylim(0, y_top)
        ax.set_ylabel('MW')
        ax.set_xlabel('Month')
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.set_title(f"Daily mean energy balance — {label}")
        ax.legend(bbox_to_anchor=(0.0, -0.32, 1.0, 0.1), loc='lower center',
                  ncol=6, mode='expand', frameon=True)
        fig.tight_layout()
        out_path = out_dir / f"dispatch_{key}.png"
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved → {out_path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    write_dispatch_plots_daily(GRIDS['current'])
