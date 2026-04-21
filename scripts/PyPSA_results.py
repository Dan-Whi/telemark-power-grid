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


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep    = "| " + " | ".join("---" for _ in cols) + " |"
    lines  = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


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
    """Write a DataFrame as csv + md + tex next to each other."""
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    (out_dir / f"{stem}.md").write_text(_df_to_markdown(df), encoding="utf-8")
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
    print(f"  saved → {(out_dir / 'energy_balance.csv').relative_to(BASE_DIR)}")
    print(f"  saved → {(out_dir / 'import_share.csv').relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 2. Dispatch stacked area plots
# ---------------------------------------------------------------------------

DISPATCH_COLORS = {
    'solar':   '#F9D71C',
    'nuclear': '#A379C2',
    'hydro':   '#6AA5D6',
    'import':  '#B0B0B0',
    'export':  '#E0E0E0',
}

DISPATCH_LABELS = {
    'solar':   'Solar',
    'nuclear': 'Nuclear',
    'hydro':   'Hydro',
    'import':  'Net import',
    'export':  'Net export',
}


def _load_hourly(results_dir: Path, key: str) -> pd.DataFrame | None:
    path = results_dir / f"hourly_{key}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=['timestamp']).set_index('timestamp')
    return df


def _plot_dispatch(ax, df: pd.DataFrame, title: str, *, date_fmt: str) -> None:
    """Stacked dispatch with export as negative fill. df is MW at any
    temporal resolution (hourly or daily)."""
    t = df.index
    solar   = df['solar_mw'].values
    nuclear = df['nuclear_mw'].values
    hydro   = df['hydro_mw'].values
    net_ext = df['net_external_mw'].values  # + = import, - = export
    imp = np.where(net_ext > 0, net_ext, 0.0)
    exp = np.where(net_ext < 0, net_ext, 0.0)  # negative

    # Stacked positive sources: solar → nuclear → hydro → import
    y0 = np.zeros_like(solar)
    y1 = y0 + solar
    y2 = y1 + nuclear
    y3 = y2 + hydro
    y4 = y3 + imp

    ax.fill_between(t, y0, y1, color=DISPATCH_COLORS['solar'],   label=DISPATCH_LABELS['solar'],   linewidth=0)
    ax.fill_between(t, y1, y2, color=DISPATCH_COLORS['nuclear'], label=DISPATCH_LABELS['nuclear'], linewidth=0)
    ax.fill_between(t, y2, y3, color=DISPATCH_COLORS['hydro'],   label=DISPATCH_LABELS['hydro'],   linewidth=0)
    ax.fill_between(t, y3, y4, color=DISPATCH_COLORS['import'],  label=DISPATCH_LABELS['import'],  linewidth=0)
    ax.fill_between(t, 0, exp, color=DISPATCH_COLORS['export'],  label=DISPATCH_LABELS['export'],  linewidth=0)

    ax.plot(t, df['total_demand_mw'].values, color='black', linewidth=1.2, label='Demand')

    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylabel('MW')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(0)


def write_dispatch_plots(results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "dispatch"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Dispatch plots ===")

    # Collect all scenarios to determine shared y-axis limits.
    scenarios_data = []
    for key, label in SCENARIOS.items():
        df = _load_hourly(results_dir, key)
        if df is None:
            print(f"  [skip] {key}: no hourly CSV")
            continue
        weekly = df.resample('1W').mean()
        scenarios_data.append((key, label, weekly))
    if not scenarios_data:
        return

    ymax = 0.0
    ymin = 0.0
    for key, label, weekly in scenarios_data:
        top = float(weekly['total_demand_mw'].max())
        top = max(top, float((weekly['hydro_mw'] + weekly['nuclear_mw']
                              + weekly['solar_mw']).max()))
        bot = float(weekly['net_external_mw'].min())
        ymax = max(ymax, top)
        ymin = min(ymin, bot)
    pad = 0.08 * max(abs(ymax), abs(ymin))

    for key, label, weekly in scenarios_data:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        _plot_dispatch(ax, weekly, label, date_fmt='%b')
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_title(label, fontsize=11)
        handles, labels_ = ax.get_legend_handles_labels()
        ax.legend(handles, labels_, loc='upper right', fontsize=8, frameon=False)
        fig.tight_layout()
        out_path = out_dir / f"dispatch_{key}.png"
        fig.savefig(out_path, dpi=150)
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

        if pct90 >= 0.01:
            mid_lon = 0.5 * (lon0 + lon1)
            mid_lat = 0.5 * (lat0 + lat1)
            ax.annotate(f'{pct90:.0%}', (mid_lon, mid_lat),
                        fontsize=6, fontweight='bold', color='#B71C1C',
                        textcoords='offset points', xytext=(4, 3),
                        bbox=dict(boxstyle='round,pad=0.1', facecolor='white',
                                  edgecolor='none', alpha=0.8),
                        zorder=10)

    # Transformer links
    for _, row in links_df.iterrows():
        bus0, bus1 = row['bus0'], row['bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                    linewidth=0.4, linestyle='--', alpha=0.3, zorder=2)

    # Bus markers
    labeled = set()
    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=3,
                    markeredgecolor='white', markeredgewidth=0.2,
                    alpha=0.5, zorder=5)
        else:
            ax.plot(lon, lat, 's', color='#212121', markersize=3.5,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)
            display = re.sub(r'_(420|300|145|132|66)$', '', bus)
            if display in MAJOR_STATIONS and display not in labeled:
                labeled.add(display)
                ax.annotate(display, (lon, lat),
                            fontsize=6, fontweight='bold', color='#212121',
                            textcoords='offset points', xytext=(5, -6),
                            bbox=dict(boxstyle='round,pad=0.15',
                                      facecolor='white', edgecolor='none',
                                      alpha=0.8),
                            zorder=9)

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
    print(f"  saved → {(out_dir / 'grid_comparison.csv').relative_to(BASE_DIR)}")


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
    'local_solar':    '#F9D71C',
    'local_nuclear':  '#7B1FA2',
    'local_hydro':    '#0D47A1',
    'import_hydro':   '#64B5F6',
    'import_nuclear': '#CE93D8',
    'import_external': '#9E9E9E',
}
SUPPLY_LABELS = {
    'local_solar':     'Local solar',
    'local_nuclear':   'Local nuclear',
    'local_hydro':     'Local hydro',
    'import_hydro':    'Imported — system hydro',
    'import_nuclear':  'Imported — system nuclear',
    'import_external': 'Imported — external grid',
}
SUPPLY_ORDER = [
    'local_solar', 'local_nuclear', 'local_hydro',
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

    # Shared y-axis across scenarios.
    ymax = 0.0
    weeklies = []
    for key, df in scens:
        weekly = df.resample('1W').mean()
        weeklies.append((key, weekly))
        stack_top = sum(weekly[layer].values for layer in SUPPLY_ORDER)
        ymax = max(ymax, float(np.max(stack_top)))
        ymax = max(ymax, float(weekly['demand'].max()))
    pad = 0.08 * ymax

    saved = []
    for key, weekly in weeklies:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        t = weekly.index
        y0 = np.zeros(len(weekly))
        for layer in SUPPLY_ORDER:
            y1 = y0 + weekly[layer].values
            ax.fill_between(t, y0, y1,
                            color=SUPPLY_COLORS[layer],
                            label=SUPPLY_LABELS[layer],
                            linewidth=0)
            y0 = y1
        ax.plot(t, weekly['demand'].values, color='black',
                linewidth=1.4, linestyle='--', label='Demand')
        ax.set_title(f'{area} — {SCENARIOS[key]}', fontsize=11)
        ax.set_ylabel('MW')
        ax.set_ylim(0, ymax + pad)
        ax.grid(True, linestyle=':', alpha=0.4)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.legend(fontsize=8, frameon=False, loc='upper right')
        fig.tight_layout()
        out_path = out_dir / f"balance_{area}_{key}.png"
        fig.savefig(out_path, dpi=150)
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

    # Current vs future grid comparison
    if GRIDS['current'].exists() and GRIDS['future'].exists():
        write_grid_comparison(GRIDS['current'], GRIDS['future'])


if __name__ == "__main__":
    main()
