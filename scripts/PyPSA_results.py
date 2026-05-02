# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Thesis Result Outputs
===========================================

Produces the figures and tables used in the thesis report.
Reads only from `results/` and `results/futureGrid/` CSVs — does not
reload PyPSA network objects.

Run: python scripts/PyPSA_results.py
Output: results/thesis/ and results/futureGrid/thesis/

Author: Daniel James Whiting
Date: 2026c
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.dates as mdates

from TelemarkResultsPlotting import (
    utm33_to_latlon, load_kommune_polys,
    VOLTAGE_MAP, VOLTAGE_WIDTHS,
)

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"

SCENARIOS = {
    '1_base': 'Base case',
    '2_increased_demand': 'Increased demand',
    '3_colocated_smr': 'Co-located SMRs',
    '4_large_nuclear': 'Large nuclear',
}

GRIDS = {
    'current': BASE_DIR / "results",
    'future':  BASE_DIR / "results" / "futureGrid",
}


_LATEX_ESCAPES = {
    '&':  r'\&',
    '%':  r'\%',
    '$':  r'\$',
    '#':  r'\#',
    '_':  r'\_',
    '{':  r'\{',
    '}':  r'\}',
    '~':  r'\textasciitilde{}',
    '^':  r'\textasciicircum{}',
    '\\': r'\textbackslash{}',
}


def _latex_escape(s: str) -> str:
    return "".join(_LATEX_ESCAPES.get(c, c) for c in s)


def _df_to_latex(df: pd.DataFrame, caption: str = "", label: str = "") -> str:
    cols = list(df.columns)
    ncol = len(cols)
    col_spec = "l" + "r" * (ncol - 1) if ncol > 1 else "l"
    lines = [
        r"\begin{table}[h!]",
        r"\centering",
    ]
    if caption:
        lines.append(rf"\caption{{{_latex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\hline")
    lines.append(" & ".join(_latex_escape(str(c)) for c in cols) + r" \\")
    lines.append(r"\hline")
    for _, row in df.iterrows():
        lines.append(" & ".join(_latex_escape(str(row[c])) for c in cols) + r" \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def _write_table(df: pd.DataFrame, out_dir: Path, stem: str,
                 caption: str = "", label: str = "") -> None:
    """Write a DataFrame as a LaTeX table."""
    (out_dir / f"{stem}.tex").write_text(
        _df_to_latex(df, caption=caption, label=label), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Energy balance table
# ---------------------------------------------------------------------------

def _energy_balance_rows(results_dir: Path) -> list[dict]:
    """Compute per-scenario energy totals from hourly_*.csv."""
    rows = []
    for key, label in SCENARIOS.items():
        path = results_dir / f"hourly_{key}.csv"
        if not path.exists():
            print(f"  [skip] {path.name} not found")
            continue
        df = pd.read_csv(path, parse_dates=['timestamp'])

        # MWh per hourly snapshot → GWh
        demand   = df['total_demand_mw'].sum()  / 1000
        hydro    = df['hydro_mw'].sum()         / 1000
        nuclear  = df['nuclear_mw'].sum()       / 1000
        solar    = df['solar_mw'].sum()         / 1000
        imp      = df['import_mw'].sum()        / 1000
        exp      = df['export_mw'].sum()        / 1000
        net_imp  = imp - exp
        share    = 100 * imp / demand if demand else 0.0

        rows.append({
            'Scenario':           label,
            'Demand (GWh)':       round(demand, 1),
            'Hydro (GWh)':        round(hydro, 1),
            'Nuclear (GWh)':      round(nuclear, 1),
            'Solar (GWh)':        round(solar, 1),
            'Net import (GWh)':   round(net_imp, 1),
            'Import share (%)': round(share, 2),
        })
    return rows


def write_energy_balance(results_dir: Path) -> None:
    out_dir = results_dir / "thesis"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _energy_balance_rows(results_dir)
    if not rows:
        print("  no hourly CSVs found, skipping energy balance")
        return

    all_data = pd.DataFrame(rows)

    # Table 1: Demand and generation
    gen_table = all_data[['Scenario', 'Demand (GWh)', 'Hydro (GWh)',
                          'Nuclear (GWh)', 'Solar (GWh)']].copy()
    _write_table(
        gen_table, out_dir, "energy_balance",
        caption="Demand and Generation per PyPSA scenario.",
        label="tab:energy_balance_current",
    )

    # Table 2: Import and import share
    imp_table = all_data[['Scenario', 'Net import (GWh)',
                          'Import share (%)']].copy()
    _write_table(
        imp_table, out_dir, "import_share",
        caption="Import and import share per PyPSA scenario",
        label="tab:impandimpsharePyPSA",
    )

    print("\n=== Energy balance ===")
    print(gen_table.to_string(index=False))
    print()
    print(imp_table.to_string(index=False))
    print(f"  saved → {(out_dir / 'energy_balance.tex').relative_to(BASE_DIR)}")
    print(f"  saved → {(out_dir / 'import_share.tex').relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 2. Dispatch stacked area plots
# ---------------------------------------------------------------------------

DISPATCH_COLORS = {
    'solar':   '#F4C430',
    'nuclear': '#A23B72',
    'hydro':   '#2E86AB',
    'import':  '#8E8A73',
    'export':  '#9BB7C9',
    'demand':  '#000000',
}

DISPATCH_LABELS = {
    'solar':   'Solar',
    'nuclear': 'Nuclear',
    'hydro':   'Hydro',
    'import':  'Import',
    'export':  'Export',
}


def _load_hourly(results_dir: Path, key: str) -> pd.DataFrame | None:
    path = results_dir / f"hourly_{key}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=['timestamp']).set_index('timestamp')
    return df


def write_dispatch_plots(results_dir: Path) -> None:
    """Weekly mean energy balance per scenario, styled to match the
    EnergyPLAN plots in EnergyPLAN_results.py."""
    out_dir = results_dir / "thesis" / "dispatch"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Dispatch plots ===")

    HOURS_PER_WEEK = 168

    for key, label in SCENARIOS.items():
        df = _load_hourly(results_dir, key)
        if df is None:
            print(f"  [skip] {key}: no hourly CSV")
            continue

        raw = df[['total_demand_mw', 'solar_mw', 'nuclear_mw',
                  'hydro_mw', 'net_external_mw']].copy()
        raw['import_mw'] = raw['net_external_mw'].clip(lower=0)
        raw['export_mw'] = (-raw['net_external_mw']).clip(lower=0)
        raw['Week'] = np.arange(len(raw)) // HOURS_PER_WEEK + 1
        w = raw.groupby('Week').mean()
        x = w.index.to_numpy()

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.stackplot(
            x,
            w['nuclear_mw'], w['solar_mw'], w['hydro_mw'], w['import_mw'],
            colors=[DISPATCH_COLORS['nuclear'], DISPATCH_COLORS['solar'],
                    DISPATCH_COLORS['hydro'], DISPATCH_COLORS['import']],
            labels=[DISPATCH_LABELS['nuclear'], DISPATCH_LABELS['solar'],
                    DISPATCH_LABELS['hydro'], DISPATCH_LABELS['import']],
        )
        ax.fill_between(x, 0, -w['export_mw'],
                        color=DISPATCH_COLORS['export'],
                        label=DISPATCH_LABELS['export'])
        ax.plot(x, w['total_demand_mw'], color=DISPATCH_COLORS['demand'],
                linewidth=1.4, label='Demand')
        ax.axhline(0, color='black', linewidth=0.6)
        ax.set_ylabel('MW')
        ax.set_xlabel('Week of year')
        ax.set_title(f"Weekly mean energy balance — {label}")
        ax.legend(bbox_to_anchor=(0.0, -0.32, 1.0, 0.1), loc='lower center',
                  ncol=6, mode='expand', frameon=True)
        fig.tight_layout()
        out_path = out_dir / f"dispatch_{key}.png"
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved → {out_path.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 3. Congestion
# ---------------------------------------------------------------------------

def _load_line_flows(results_dir: Path, key: str) -> pd.DataFrame | None:
    path = results_dir / f"lines-p0_{key}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=['snapshot']).set_index('snapshot')
    return df


def _load_line_snom(results_dir: Path) -> pd.Series:
    df = pd.read_csv(results_dir / "network_lines.csv")
    return df.set_index('line')['s_nom']


def _loading_pct(results_dir: Path, key: str) -> pd.DataFrame | None:
    flows = _load_line_flows(results_dir, key)
    if flows is None:
        return None
    snom = _load_line_snom(results_dir)
    snom = snom.reindex(flows.columns)
    loading = 100.0 * flows.abs().div(snom, axis=1)
    return loading


def _peak_snapshot_table(
    loading: pd.DataFrame,
    hourly: pd.DataFrame,
    top_n: int = 15,
) -> tuple[pd.Timestamp, pd.DataFrame]:
    peak_hour = hourly['total_demand_mw'].idxmax()
    snapshot = loading.loc[peak_hour].sort_values(ascending=False).head(top_n)
    table = snapshot.reset_index()
    table.columns = ['Line', 'Loading (%)']
    table['Loading (%)'] = table['Loading (%)'].round(1)
    return peak_hour, table


def _summary_row(loading: pd.DataFrame) -> dict:
    mean_per_line = loading.mean()
    return {
        'Lines >80% mean':  int((mean_per_line > 80).sum()),
        'Lines >95% mean':  int((mean_per_line > 95).sum()),
        'Mean loading (%)': round(mean_per_line.mean(), 1),
    }


def write_congestion(grid_label: str, results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "congestion"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Congestion — {grid_label} grid ===")

    summary_rows = []
    for key, label in SCENARIOS.items():
        loading = _loading_pct(results_dir, key)
        if loading is None:
            print(f"  [skip] {key}: no lines-p0 CSV")
            continue
        hourly = _load_hourly(results_dir, key)

        # 1 — peak snapshot
        peak_hour, peak_table = _peak_snapshot_table(loading, hourly)
        peak_path = out_dir / f"peak_snapshot_{key}.csv"
        peak_table.to_csv(peak_path, index=False)
        print(f"  [{key}] peak demand hour: {peak_hour}")

        # 2 — summary row
        row = {'Scenario': label}
        row.update(_summary_row(loading))
        summary_rows.append(row)

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        _write_table(
            summary, out_dir, "congestion_summary",
            caption=f"Congestion summary during peak demand hour per scenario ({grid_label} grid)",
            label=f"tab:congestion_summary_{grid_label}",
        )
        print("  congestion summary:")
        print(summary.to_string(index=False))
    print(f"  saved → {out_dir.relative_to(BASE_DIR)}")


def _load_network_static(results_dir: Path):
    """Load bus coordinates and line/link definitions from a results dir."""
    buses_df = pd.read_csv(results_dir / 'network_buses.csv')
    lines_df = pd.read_csv(results_dir / 'network_lines.csv')
    links_df = pd.read_csv(results_dir / 'network_links.csv')
    bus_latlon = {}
    for _, row in buses_df.iterrows():
        if row['x_utm'] != 0 and row['y_utm'] != 0:
            lat, lon = utm33_to_latlon(row['x_utm'], row['y_utm'])
            bus_latlon[row['bus']] = (lat, lon)
    return buses_df, lines_df, links_df, bus_latlon


MAJOR_STATIONS = [
    'Rød', 'Porsgrunn', 'Bamble', 'Grenland', 'Tokke', 'Vinje',
    'Songa', 'Kjela', 'Rjukan', 'Vemorktoppen', 'Flatin', 'Hauen',
    'Nordagutu', 'Eidsborg', 'Hjartdøla', 'Einangsmoen',
    'Herøy', 'Brevik', 'Sørtveit', 'TINNESGATA', 'Hovholt',
    'Gromstul', 'Knardalstrand', 'Roligheten', 'Såheim', 'Mår',
]


def _plot_congestion_heatmap(
    results_dir: Path,
    scenario_key: str,
    grid_label: str,
    out_path: Path,
) -> None:
    """Network map with lines colored by annual congestion frequency."""
    buses_df, lines_df, links_df, bus_latlon = _load_network_static(results_dir)
    kommune_polys = load_kommune_polys()
    label = SCENARIOS[scenario_key]

    flows_path = results_dir / f'lines-p0_{scenario_key}.csv'
    if not flows_path.exists():
        print(f"  [skip] {flows_path.name} not found")
        return
    flows = pd.read_csv(flows_path, index_col=0)
    n_hours = len(flows)

    # Compute congestion frequency per line
    line_data = {}
    for _, row in lines_df.iterrows():
        line_name = row['line']
        s_nom = row['s_nom']
        bus0, bus1 = row['bus0'], row['bus1']
        v = VOLTAGE_MAP.get(int(s_nom), 132)

        if line_name in flows.columns and s_nom > 0:
            loading = flows[line_name].abs() / s_nom
            pct_above_90 = (loading >= 0.9).sum() / n_hours
            pct_above_70 = (loading >= 0.7).sum() / n_hours
        else:
            pct_above_90 = 0
            pct_above_70 = 0

        line_data[line_name] = {
            'bus0': bus0, 'bus1': bus1, 's_nom': s_nom, 'voltage': v,
            'pct_above_90': pct_above_90, 'pct_above_70': pct_above_70,
        }

    # --- Figure ---
    fig, ax = plt.subplots(1, 1, figsize=(8, 10))
    ax.set_facecolor('#F5F5F5')

    mean_lat = np.mean([lat for lat, lon in bus_latlon.values()])
    lon_correction = np.cos(np.deg2rad(mean_lat))
    if lon_correction <= 0 or np.isnan(lon_correction):
        lon_correction = np.cos(np.deg2rad(59.5))
    ax.set_aspect(1.0 / lon_correction)

    # Kommune boundaries
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                edgecolor='#BDBDBD', linewidth=0.5, zorder=1)
        ax.text(np.mean(km['lons']), np.mean(km['lats']), km['name'],
                fontsize=5.5, ha='center', va='center', color='#999999',
                fontstyle='italic', zorder=2)

    # Draw lines colored by congestion frequency
    for line_name, ld in line_data.items():
        bus0, bus1 = ld['bus0'], ld['bus1']
        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue

        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]
        v = ld['voltage']
        base_width = VOLTAGE_WIDTHS.get(v, 1.0)
        pct90 = ld['pct_above_90']
        pct70 = ld['pct_above_70']

        if pct90 >= 0.50:
            color, width, alpha = '#B71C1C', base_width * 3.0, 0.95
        elif pct90 >= 0.10:
            color, width, alpha = '#D32F2F', base_width * 2.5, 0.90
        elif pct90 >= 0.01:
            color, width, alpha = '#EF6C00', base_width * 2.0, 0.85
        elif pct70 >= 0.10:
            color, width, alpha = '#F9A825', base_width * 1.6, 0.75
        elif pct70 >= 0.01:
            color, width, alpha = '#FFD54F', base_width * 1.3, 0.65
        else:
            color, width, alpha = '#A5D6A7', base_width * 0.7, 0.35

        ax.plot([lon0, lon1], [lat0, lat1], color=color,
                linewidth=width, alpha=alpha, zorder=3,
                solid_capstyle='round')

    # Transformer links
    for _, row in links_df.iterrows():
        bus0, bus1 = row['bus0'], row['bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                    linewidth=0.4, linestyle='--', alpha=0.3, zorder=2)

    # Bus markers (no labels — keeps the map clean)
    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=3,
                    markeredgecolor='white', markeredgewidth=0.2,
                    alpha=0.5, zorder=5)
        else:
            ax.plot(lon, lat, 's', color='#212121', markersize=3.5,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)

    # Legend
    legend_elements = [
        mlines.Line2D([], [], color='#B71C1C', lw=3.5,
                      label='>90% loading ≥50% of hours'),
        mlines.Line2D([], [], color='#D32F2F', lw=3.0,
                      label='>90% loading 10–50% of hours'),
        mlines.Line2D([], [], color='#EF6C00', lw=2.5,
                      label='>90% loading 1–10% of hours'),
        mlines.Line2D([], [], color='#F9A825', lw=2.0,
                      label='>70% loading ≥10% of hours'),
        mlines.Line2D([], [], color='#FFD54F', lw=1.5,
                      label='>70% loading 1–10% of hours'),
        mlines.Line2D([], [], color='#A5D6A7', lw=1.0,
                      label='No significant congestion'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=7,
              framealpha=0.95, edgecolor='#CCCCCC',
              title='Congestion frequency (8,784 hours)', title_fontsize=8)

    ax.set_title(f'Congestion frequency — {label} ({grid_label} grid)',
                 fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel('Longitude', fontsize=9)
    ax.set_ylabel('Latitude', fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def write_congestion_maps(grid_label: str, results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "congestion"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Congestion maps — {grid_label} grid ===")

    for key in SCENARIOS:
        out_path = out_dir / f"congestion_map_{key}_{grid_label}.png"
        _plot_congestion_heatmap(results_dir, key, grid_label, out_path)
        print(f"  saved → {out_path.relative_to(BASE_DIR)}")


def write_grid_comparison(current_dir: Path, future_dir: Path) -> None:
    """Table showing lines with biggest mean-loading reduction from the
    420 kV upgrade, averaged across all four scenarios."""
    out_dir = current_dir / "thesis" / "congestion"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Current vs future grid comparison ===")

    reductions: dict[str, list[float]] = {}
    current_vals: dict[str, list[float]] = {}
    future_vals: dict[str, list[float]] = {}

    for key in SCENARIOS:
        flows_c = _load_line_flows(current_dir, key)
        snom_c = _load_line_snom(current_dir).reindex(flows_c.columns)
        mean_c = (100 * flows_c.abs().div(snom_c, axis=1)).mean()

        flows_f = _load_line_flows(future_dir, key)
        snom_f = _load_line_snom(future_dir).reindex(flows_f.columns)
        mean_f = (100 * flows_f.abs().div(snom_f, axis=1)).mean()

        common = mean_c.index.intersection(mean_f.index)
        for line in common:
            reductions.setdefault(line, []).append(mean_c[line] - mean_f[line])
            current_vals.setdefault(line, []).append(mean_c[line])
            future_vals.setdefault(line, []).append(mean_f[line])

    # Average across scenarios
    avg_reduction = {line: np.mean(vals) for line, vals in reductions.items()}
    avg_current = {line: np.mean(vals) for line, vals in current_vals.items()}
    avg_future = {line: np.mean(vals) for line, vals in future_vals.items()}

    # Top 10 most relieved
    top = sorted(avg_reduction.items(), key=lambda x: x[1], reverse=True)[:10]
    rows = []
    for line, red in top:
        rows.append({
            'Line': line,
            'Current (%)': round(avg_current[line], 1),
            'Future (%)': round(avg_future[line], 1),
            'Reduction (pp)': round(red, 1),
        })

    table = pd.DataFrame(rows)
    _write_table(
        table, out_dir, "grid_comparison",
        caption="Lines with largest mean loading reduction from 420 kV upgrade (averaged across scenarios)",
        label="tab:grid_comparison",
    )
    print(table.to_string(index=False))
    print(f"  saved → {(out_dir / 'grid_comparison.tex').relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 4. Import / export
# ---------------------------------------------------------------------------

SCENARIO_COLORS = {
    '1_base':              '#1565C0',
    '2_increased_demand':  '#E65100',
    '3_colocated_smr':     '#2E7D32',
    '4_large_nuclear':     '#7B1FA2',
}


def _load_generators_p(results_dir: Path, key: str) -> pd.DataFrame | None:
    path = results_dir / f"generators-p_{key}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=['snapshot']).set_index('snapshot')



def _plot_exchange_weekly(results_dir: Path, out_path: Path) -> None:
    """Weekly mean net exchange for all scenarios overlaid as filled areas
    from zero, plus an outline line, in a single plot window."""
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)

    plotted = False
    for key, label in SCENARIOS.items():
        df = _load_hourly(results_dir, key)
        if df is None:
            continue
        weekly = df['net_external_mw'].resample('1W').mean()
        color = SCENARIO_COLORS.get(key)
        ax.fill_between(weekly.index, 0, weekly.values,
                        color=color, alpha=0.25, linewidth=0)
        ax.plot(weekly.index, weekly.values,
                color=color, linewidth=1.4, label=label)
        plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax.axhline(0, color='black', linewidth=0.6)
    ax.set_ylabel('Weekly mean net exchange (MW)   + import · − export')
    ax.set_title('Weekly mean net exchange')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.legend(fontsize=9, frameon=False, loc='best')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def write_exchange(results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "exchange"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Import / export ===")

    _plot_exchange_weekly(results_dir, out_dir / "exchange_weekly.png")
    print(f"  saved → {(out_dir / 'exchange_weekly.png').relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 5. Generation vs demand at buses of interest (hour-of-day × day-of-year)
# ---------------------------------------------------------------------------

GRENLAND_BUSES = [
    'Herøya_3_300', 'Herøy_300', 'Herøya_1_132', 'Herøya_2a_132', 'Herøya_2b_132',
    'Knardalstrand_132', 'Roligheten_132',
    'Porsgrunn_132', 'Porsgrunn_300',
    'Grenland_132', 'Grenland_420', 'Rød_132', 'Rød_300', 'Rød_420', 'Gromstul_132',
    'Bamble', 'Brevik', 'Brevik_24kV', 'Langesund', 'Myrene',
    'RØNNINGEN_TRANSFORMATORSTASJON',
]

AREA_BUSES = {
    'Grenland': GRENLAND_BUSES,
}


def _scenarios_dir_for(results_dir: Path) -> Path:
    if results_dir.name == 'futureGrid':
        return BASE_DIR / "scenarios" / "future"
    return BASE_DIR / "scenarios"


def _load_area_timeseries(
    results_dir: Path,
    scenario_key: str,
    bus_list: list[str],
) -> pd.DataFrame | None:
    """Return hourly DataFrame for an area: gen_solar, gen_nuclear, gen_hydro,
    demand, net (= gen_total - demand). Indexed by snapshot timestamp."""
    scen_dir = _scenarios_dir_for(results_dir) / scenario_key
    if not scen_dir.exists():
        return None

    snapshots = pd.read_csv(scen_dir / "snapshots.csv")
    ts_col = snapshots.columns[0]
    timestamps = pd.to_datetime(snapshots[ts_col])

    # --- generators ---
    gens = pd.read_csv(scen_dir / "generators.csv")
    gens_in_area = gens[gens['bus'].isin(bus_list)]
    gp = _load_generators_p(results_dir, scenario_key)
    if gp is None:
        return None

    def _sum_carrier(carrier: str) -> pd.Series:
        names = gens_in_area.loc[gens_in_area['carrier'] == carrier, 'name'].tolist()
        names = [n for n in names if n in gp.columns]
        if not names:
            return pd.Series(0.0, index=gp.index)
        return gp[names].sum(axis=1)

    solar   = _sum_carrier('solar')
    nuclear = _sum_carrier('nuclear')
    hydro   = _sum_carrier('hydro')

    # --- loads ---
    loads = pd.read_csv(scen_dir / "loads.csv")
    loads_in_area = loads[loads['bus'].isin(bus_list)]['name'].tolist()
    loads_p = pd.read_csv(scen_dir / "loads-p_set.csv", index_col=0)
    present = [n for n in loads_in_area if n in loads_p.columns]
    if present:
        demand_vals = loads_p[present].sum(axis=1).values
    else:
        demand_vals = np.zeros(len(gp))
    demand = pd.Series(demand_vals[:len(gp)], index=gp.index)

    df = pd.DataFrame({
        'gen_solar':   solar,
        'gen_nuclear': nuclear,
        'gen_hydro':   hydro,
        'demand':      demand,
    })
    df['gen_total'] = df['gen_solar'] + df['gen_nuclear'] + df['gen_hydro']
    df['net'] = df['gen_total'] - df['demand']
    return df


SUPPLY_COLORS = {
    'local_nuclear':   DISPATCH_COLORS['nuclear'],
    'local_solar':     DISPATCH_COLORS['solar'],
    'local_hydro':     DISPATCH_COLORS['hydro'],
    'import_hydro':    '#A8C8DA',  # lighter shade of dispatch hydro
    'import_external': DISPATCH_COLORS['import'],
}
SUPPLY_LABELS = {
    'local_nuclear':   'Nuclear (local)',
    'local_solar':     'Solar (local)',
    'local_hydro':     'Hydro (local)',
    'import_hydro':    'Hydro (import)',
    'import_external': 'Grid (import)',
}
SUPPLY_ORDER = [
    'local_nuclear', 'local_solar', 'local_hydro',
    'import_hydro', 'import_external',
]


def _area_supply_breakdown(
    results_dir: Path,
    scenario_key: str,
    area_df: pd.DataFrame,
) -> pd.DataFrame:
    """Split area supply into local + imported-by-system-mix sources.

    Imports are attributed to hydro / nuclear / external using the hour's
    system-wide generation mix. Export surplus hours are left as zero net
    import (local sources still shown, demand line drops below the stack).
    """
    hourly = _load_hourly(results_dir, scenario_key)

    local_solar   = area_df['gen_solar'].values
    local_nuclear = area_df['gen_nuclear'].values
    local_hydro   = area_df['gen_hydro'].values
    demand        = area_df['demand'].values
    local_total   = local_solar + local_nuclear + local_hydro
    net_import    = np.maximum(demand - local_total, 0.0)

    # Rest-of-system mix: subtract the area's own generation so we don't
    # attribute the area's own reactors back to its imports.
    rest_hydro   = np.maximum(hourly['hydro_mw'].values   - local_hydro,   0.0)
    rest_nuclear = np.maximum(hourly['nuclear_mw'].values - local_nuclear, 0.0)
    rest_solar   = np.maximum(hourly['solar_mw'].values   - local_solar,   0.0)
    sys_import   = np.maximum(hourly['import_mw'].values, 0.0)
    rest_total = rest_hydro + rest_nuclear + rest_solar + sys_import
    rest_total_safe = np.where(rest_total > 0, rest_total, 1.0)
    f_hydro   = rest_hydro   / rest_total_safe
    f_nuclear = rest_nuclear / rest_total_safe
    f_ext     = sys_import   / rest_total_safe

    breakdown = pd.DataFrame({
        'local_solar':     local_solar,
        'local_nuclear':   local_nuclear,
        'local_hydro':     local_hydro,
        'import_hydro':    net_import * f_hydro,
        'import_nuclear':  net_import * f_nuclear,
        'import_external': net_import * f_ext,
        'demand':          demand,
    }, index=area_df.index)
    return breakdown


def _plot_area_supply_stack(
    area: str,
    supply_by_scenario: dict[str, pd.DataFrame],
    out_dir: Path,
) -> list[Path]:
    scens = [(k, supply_by_scenario[k]) for k in SCENARIOS if k in supply_by_scenario]
    if not scens:
        return []

    HOURS_PER_WEEK = 168

    # Aggregate to weekly mean by integer week (matches dispatch x-axis).
    ymax = 0.0
    weeklies = []
    for key, df in scens:
        raw = df.copy()
        raw['Week'] = np.arange(len(raw)) // HOURS_PER_WEEK + 1
        w = raw.groupby('Week').mean()
        weeklies.append((key, w))
        stack_top = sum(w[layer].values for layer in SUPPLY_ORDER)
        ymax = max(ymax, float(np.max(stack_top)))
        ymax = max(ymax, float(w['demand'].max()))
    pad = 0.08 * ymax

    saved = []
    for key, w in weeklies:
        x = w.index.to_numpy()
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.stackplot(
            x,
            *[w[layer].values for layer in SUPPLY_ORDER],
            colors=[SUPPLY_COLORS[layer] for layer in SUPPLY_ORDER],
            labels=[SUPPLY_LABELS[layer] for layer in SUPPLY_ORDER],
        )
        ax.plot(x, w['demand'].values, color=DISPATCH_COLORS['demand'],
                linewidth=1.4, label='Demand')
        ax.axhline(0, color='black', linewidth=0.6)
        ax.set_ylabel('MW')
        ax.set_xlabel('Week of year')
        ax.set_title(f"Weekly mean {area} balance — {SCENARIOS[key]}")
        ax.set_ylim(0, ymax + pad)
        ax.legend(bbox_to_anchor=(0.0, -0.32, 1.0, 0.1), loc='lower center',
                  ncol=6, mode='expand', frameon=True)
        fig.tight_layout()
        out_path = out_dir / f"balance_{area}_{key}.png"
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(out_path)
    return saved


def write_area_balance(results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "area_balance"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Area balance ===")

    summary_rows = []
    for area, buses in AREA_BUSES.items():
        supply_by_scenario: dict[str, pd.DataFrame] = {}
        for key in SCENARIOS:
            df = _load_area_timeseries(results_dir, key, buses)
            if df is None:
                continue
            supply = _area_supply_breakdown(results_dir, key, df)
            supply_by_scenario[key] = supply
            summary_rows.append({
                'Scenario':         SCENARIOS[key],
                'Generation (GWh)': round(df['gen_total'].sum() / 1000, 1),
                'Demand (GWh)':     round(df['demand'].sum() / 1000, 1),
                'Net (GWh)':        round(df['net'].sum() / 1000, 1),
            })
        if supply_by_scenario:
            saved = _plot_area_supply_stack(area, supply_by_scenario, out_dir)
            for p in saved:
                print(f"  saved → {p.relative_to(BASE_DIR)}")

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        _write_table(
            summary, out_dir, "area_balance_summary",
            caption="Annual generation vs demand in Grenland",
            label="tab:area_balance_current",
        )
        print("  summary:")
        print(summary.to_string(index=False))


# ---------------------------------------------------------------------------
# 6. SMR vs Large Nuclear flow delta
# ---------------------------------------------------------------------------

def write_smr_vs_ln_delta(grid_label: str, results_dir: Path) -> None:
    """Top-15 lines where co-located SMRs (scenario 3) and large nuclear
    (scenario 4) differ most in mean loading. Positive delta = LN loads the
    line more than SMR — i.e. distributed SMRs relieve it."""
    out_dir = results_dir / "thesis" / "congestion"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== SMR vs Large Nuclear flow delta — {grid_label} grid ===")

    smr = _loading_pct(results_dir, '3_colocated_smr')
    ln  = _loading_pct(results_dir, '4_large_nuclear')
    if smr is None or ln is None:
        print("  [skip] missing lines-p0 for scenario 3 or 4")
        return

    common = smr.columns.intersection(ln.columns)
    smr_mean = smr[common].mean()
    ln_mean  = ln[common].mean()
    delta = ln_mean - smr_mean
    top = delta.abs().sort_values(ascending=False).head(15).index

    rows = []
    for line in top:
        rows.append({
            'Line': line,
            'SMR (%)': round(smr_mean[line], 1),
            'Large nuclear (%)': round(ln_mean[line], 1),
            'Delta (pp)': round(delta[line], 1),
        })
    table = pd.DataFrame(rows)
    _write_table(
        table, out_dir, f"smr_vs_ln_delta_{grid_label}",
        caption=(f"Lines with the largest mean-loading change between "
                 f"co-located SMRs and large nuclear ({grid_label} grid). "
                 f"Positive values indicate the large-nuclear scenario loads "
                 f"the line more — i.e. distributed SMRs relieve it."),
        label=f"tab:smr_vs_ln_delta_{grid_label}",
    )
    print(table.to_string(index=False))
    print(f"  saved → {(out_dir / f'smr_vs_ln_delta_{grid_label}.tex').relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 7. Nuclear relief map (Grenland)
# ---------------------------------------------------------------------------

HEROYA_BUSES = [
    'Herøya_3_300', 'Herøy_300', 'Herøya_1_132',
    'Herøya_2a_132', 'Herøya_2b_132',
    'Knardalstrand_132', 'Roligheten_132',
    'Porsgrunn_132', 'Porsgrunn_300',
]


def _zoom_bbox(
    bus_latlon: dict,
    bus_list: list[str],
    pad_lat: float,
    pad_lon: float,
    fallback: tuple[float, float, float, float] = (8.5, 10.0, 58.8, 59.6),
) -> tuple[float, float, float, float]:
    lats, lons = [], []
    for bus in bus_list:
        if bus in bus_latlon:
            lat, lon = bus_latlon[bus]
            lats.append(lat)
            lons.append(lon)
    if not lats:
        return fallback
    return (min(lons) - pad_lon, max(lons) + pad_lon,
            min(lats) - pad_lat, max(lats) + pad_lat)


def _relief_color_width(delta_pp: float, base_width: float
                        ) -> tuple[str, float, float]:
    """Map a mean-loading delta (pp, baseline minus scenario) to a colour,
    width and alpha. Positive delta = relief (green); negative = extra load
    (red); small delta = grey context."""
    a = abs(delta_pp)
    if a < 5:
        return '#BDBDBD', base_width * 0.6, 0.35
    if delta_pp > 0:
        if a >= 30:   return '#1B5E20', base_width * 3.2, 0.95
        if a >= 15:   return '#2E7D32', base_width * 2.4, 0.90
        return '#66BB6A', base_width * 1.7, 0.80
    else:
        if a >= 30:   return '#B71C1C', base_width * 3.2, 0.95
        if a >= 15:   return '#D32F2F', base_width * 2.4, 0.90
        return '#EF5350', base_width * 1.7, 0.80


def _plot_relief_panel(
    ax,
    results_dir: Path,
    scenario_key: str,
    baseline_key: str,
    title: str,
    bbox: tuple[float, float, float, float],
    bus_latlon: dict,
    lines_df: pd.DataFrame,
    links_df: pd.DataFrame,
    kommune_polys: list,
    annotate_threshold_pp: float = 10.0,
) -> None:
    lon_min, lon_max, lat_min, lat_max = bbox
    ax.set_facecolor('#F5F5F5')

    mean_lat = 0.5 * (lat_min + lat_max)
    lon_correction = np.cos(np.deg2rad(mean_lat))
    if lon_correction <= 0 or np.isnan(lon_correction):
        lon_correction = np.cos(np.deg2rad(59.0))
    ax.set_aspect(1.0 / lon_correction)
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)

    # Kommune boundaries
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                edgecolor='#BDBDBD', linewidth=0.5, zorder=1)
        cx, cy = np.mean(km['lons']), np.mean(km['lats'])
        if lon_min < cx < lon_max and lat_min < cy < lat_max:
            ax.text(cx, cy, km['name'], fontsize=6, ha='center', va='center',
                    color='#9E9E9E', fontstyle='italic', zorder=2)

    # Mean loading per line
    base = _loading_pct(results_dir, baseline_key)
    scen = _loading_pct(results_dir, scenario_key)
    if base is None or scen is None:
        ax.set_title(f"{title} — missing data", fontsize=10)
        return
    common = base.columns.intersection(scen.columns)
    delta = base[common].mean() - scen[common].mean()  # >0 = relief

    for _, row in lines_df.iterrows():
        line_name = row['line']
        bus0, bus1 = row['bus0'], row['bus1']
        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue
        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]
        v = VOLTAGE_MAP.get(int(row['s_nom']), 132)
        base_width = VOLTAGE_WIDTHS.get(v, 1.0)
        d_pp = float(delta.get(line_name, 0.0))
        color, width, alpha = _relief_color_width(d_pp, base_width)
        ax.plot([lon0, lon1], [lat0, lat1], color=color,
                linewidth=width, alpha=alpha, zorder=3,
                solid_capstyle='round')

        if abs(d_pp) >= annotate_threshold_pp:
            mid_lon = 0.5 * (lon0 + lon1)
            mid_lat = 0.5 * (lat0 + lat1)
            if not (lon_min < mid_lon < lon_max
                    and lat_min < mid_lat < lat_max):
                continue
            sign = '+' if d_pp > 0 else '−'
            text_color = '#1B5E20' if d_pp > 0 else '#B71C1C'
            ax.annotate(f'{sign}{abs(d_pp):.0f}', (mid_lon, mid_lat),
                        fontsize=6, fontweight='bold', color=text_color,
                        textcoords='offset points', xytext=(4, 3),
                        bbox=dict(boxstyle='round,pad=0.1',
                                  facecolor='white', edgecolor='none',
                                  alpha=0.85),
                        zorder=10)

    # Transformer links
    for _, row in links_df.iterrows():
        bus0, bus1 = row['bus0'], row['bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                    linewidth=0.4, linestyle='--', alpha=0.4, zorder=2)

    # Bus markers and labels for major Grenland stations
    labeled = set()
    for bus, (lat, lon) in bus_latlon.items():
        if not (lon_min < lon < lon_max and lat_min < lat < lat_max):
            continue
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3,
                    alpha=0.6, zorder=5)
        else:
            ax.plot(lon, lat, 's', color='#212121', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)
            display = re.sub(r'_(420|300|145|132|66)$', '', bus)
            if display in MAJOR_STATIONS and display not in labeled:
                labeled.add(display)
                ax.annotate(display, (lon, lat),
                            fontsize=7, fontweight='bold', color='#212121',
                            textcoords='offset points', xytext=(5, -6),
                            bbox=dict(boxstyle='round,pad=0.15',
                                      facecolor='white', edgecolor='none',
                                      alpha=0.85),
                            zorder=9)

    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Longitude', fontsize=8)
    ax.set_ylabel('Latitude', fontsize=8)
    ax.tick_params(labelsize=7)


RELIEF_LEGEND_ELEMENTS = [
    mlines.Line2D([], [], color='#2E7D32', lw=3.5, label='Relief'),
    mlines.Line2D([], [], color='#D32F2F', lw=3.5, label='Extra load'),
    mlines.Line2D([], [], color='#BDBDBD', lw=1.5, label='|Δ| < 5 pp'),
]


def _save_relief_figure(
    results_dir: Path,
    scenario_key: str,
    baseline_key: str,
    grid_label: str,
    scenario_label: str,
    area_label: str,
    bbox: tuple[float, float, float, float],
    bus_latlon: dict,
    lines_df: pd.DataFrame,
    links_df: pd.DataFrame,
    kommune_polys: list,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    _plot_relief_panel(
        ax, results_dir, scenario_key, baseline_key,
        f'{scenario_label} vs Increased demand — {area_label} '
        f'({grid_label} grid)',
        bbox, bus_latlon, lines_df, links_df, kommune_polys,
    )
    fig.legend(handles=RELIEF_LEGEND_ELEMENTS, loc='lower center', ncol=3,
               fontsize=12, frameon=True, edgecolor='#CCCCCC',
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def write_nuclear_relief_map(grid_label: str, results_dir: Path) -> None:
    """Per-scenario, per-area maps showing where each nuclear scenario
    (SMR, Large nuclear) relieves or further loads the network compared
    with the increased-demand baseline (no nuclear)."""
    out_dir = results_dir / "thesis" / "congestion"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Nuclear relief maps — {grid_label} grid ===")

    buses_df, lines_df, links_df, bus_latlon = _load_network_static(results_dir)
    kommune_polys = load_kommune_polys()

    areas = {
        'grenland': ('Grenland', GRENLAND_BUSES, 0.20, 0.40),
        'heroya':   ('Herøya',   HEROYA_BUSES,   0.05, 0.10),
    }
    scenarios = {
        'smr': ('3_colocated_smr', 'Co-located SMRs'),
        'ln':  ('4_large_nuclear', 'Large nuclear'),
    }

    for area_key, (area_label, bus_list, pad_lat, pad_lon) in areas.items():
        bbox = _zoom_bbox(bus_latlon, bus_list, pad_lat, pad_lon)
        for scen_short, (scen_key, scen_label) in scenarios.items():
            out_path = out_dir / (
                f"nuclear_relief_{area_key}_{scen_short}_{grid_label}.png"
            )
            _save_relief_figure(
                results_dir, scen_key, '2_increased_demand', grid_label,
                scen_label, area_label, bbox, bus_latlon,
                lines_df, links_df, kommune_polys, out_path,
            )
            print(f"  saved → {out_path.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 8. Curtailment check
# ---------------------------------------------------------------------------

CURTAILMENT_TOL_MW = 0.1  # ignore numerical noise below this


def _scenario_curtailment(
    results_dir: Path,
    scenario_key: str,
) -> dict | None:
    """Per-carrier curtailment: available (p_nom × p_max_pu) − dispatched."""
    scen_dir = _scenarios_dir_for(results_dir) / scenario_key
    if not scen_dir.exists():
        return None
    gens = pd.read_csv(scen_dir / "generators.csv")
    pmax = pd.read_csv(scen_dir / "generators-p_max_pu.csv", index_col=0)
    p = _load_generators_p(results_dir, scenario_key)
    if p is None:
        return None

    out: dict = {}
    for carrier in ('hydro', 'solar'):
        names = gens.loc[gens['carrier'] == carrier, 'name'].tolist()
        names = [n for n in names if n in p.columns and n in pmax.columns]
        if not names:
            out[carrier] = (0.0, 0)
            continue
        p_nom = gens.set_index('name').loc[names, 'p_nom']
        available = pmax[names].mul(p_nom, axis=1)
        dispatched = p[names].copy()
        # Align indices: pmax uses integer hour, p uses timestamps. Reset to
        # positional comparison.
        avail_arr = available.values
        disp_arr  = dispatched.values
        n = min(len(avail_arr), len(disp_arr))
        spill = np.maximum(avail_arr[:n] - disp_arr[:n], 0.0)
        # Spill below tolerance is numerical noise.
        spill_per_hour = spill.sum(axis=1)
        total_spill_gwh = spill_per_hour.sum() / 1000
        hours_with_spill = int((spill_per_hour > CURTAILMENT_TOL_MW).sum())
        out[carrier] = (round(total_spill_gwh, 2), hours_with_spill)
    return out


def write_curtailment(grid_label: str, results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "curtailment"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Curtailment — {grid_label} grid ===")

    rows = []
    for key, label in SCENARIOS.items():
        result = _scenario_curtailment(results_dir, key)
        if result is None:
            print(f"  [skip] {key}: missing scenario or results data")
            continue
        hydro_gwh, hydro_h = result.get('hydro', (0.0, 0))
        solar_gwh, solar_h = result.get('solar', (0.0, 0))
        rows.append({
            'Scenario':           label,
            'Hydro spill (GWh)':  hydro_gwh,
            'Hydro spill (h)':    hydro_h,
            'Solar spill (GWh)':  solar_gwh,
            'Solar spill (h)':    solar_h,
        })

    if not rows:
        print("  no scenarios produced curtailment data")
        return

    table = pd.DataFrame(rows)
    _write_table(
        table, out_dir, f"curtailment_summary_{grid_label}",
        caption=(f"Renewable curtailment per scenario ({grid_label} grid). "
                 f"Spill = (p\\_nom × p\\_max\\_pu) − dispatched, summed over "
                 f"hydro and solar generators."),
        label=f"tab:curtailment_{grid_label}",
    )
    print(table.to_string(index=False))
    print(f"  saved → {(out_dir / f'curtailment_summary_{grid_label}.tex').relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # Grid-invariant outputs (energy balance, dispatch, exchange, area balance)
    # are generated once from the current-grid results — future-grid dispatch
    # and energy balances are identical within rounding, so duplicating them
    # would just clutter the thesis folder.
    current_dir = GRIDS['current']
    if current_dir.exists():
        write_energy_balance(current_dir)
        write_dispatch_plots(current_dir)
        write_exchange(current_dir)
        write_area_balance(current_dir)
    else:
        print(f"[current] {current_dir} does not exist, skipping")

    # Congestion differs between grids — run for both.
    for grid_label, results_dir in GRIDS.items():
        if not results_dir.exists():
            print(f"[{grid_label}] {results_dir} does not exist, skipping")
            continue
        write_congestion(grid_label, results_dir)
        write_congestion_maps(grid_label, results_dir)
        write_smr_vs_ln_delta(grid_label, results_dir)
        write_nuclear_relief_map(grid_label, results_dir)
        write_curtailment(grid_label, results_dir)

    # Current vs future grid comparison
    if GRIDS['current'].exists() and GRIDS['future'].exists():
        write_grid_comparison(GRIDS['current'], GRIDS['future'])


if __name__ == "__main__":
    main()
