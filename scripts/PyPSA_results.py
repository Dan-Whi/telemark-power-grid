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
import math
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.dates as mdates
import matplotlib.patheffects as pe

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
    EnergyPLAN plots in EnergyPLAN_results.py.
    Exports are not drawn below the x-axis (visible above the demand line
    as the gap between the stack top and the demand curve). The y-axis is
    scaled equally across all scenarios for visual comparability."""
    out_dir = results_dir / "thesis" / "dispatch"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Dispatch plots ===")

    HOURS_PER_WEEK = 168

    # First pass: compute weekly aggregates per scenario.
    weekly_per_scen = {}
    for key in SCENARIOS:
        df = _load_hourly(results_dir, key)
        if df is None:
            print(f"  [skip] {key}: no hourly CSV")
            continue
        raw = df[['total_demand_mw', 'solar_mw', 'nuclear_mw',
                  'hydro_mw', 'net_external_mw']].copy()
        raw['import_mw'] = raw['net_external_mw'].clip(lower=0)
        raw['Week'] = np.arange(len(raw)) // HOURS_PER_WEEK + 1
        weekly_per_scen[key] = raw.groupby('Week').mean()

    # Common y-axis upper bound: max of stack height (or demand) across all scenarios.
    stack_cols = ['nuclear_mw', 'solar_mw', 'hydro_mw', 'import_mw']
    global_max = max(
        max(w[stack_cols].sum(axis=1).max(), w['total_demand_mw'].max())
        for w in weekly_per_scen.values()
    )
    y_top = global_max * 1.05  # 5% headroom

    # Second pass: plot each scenario with a shared y-axis.
    for key, w in weekly_per_scen.items():
        label = SCENARIOS[key]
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
        ax.plot(x, w['total_demand_mw'], color=DISPATCH_COLORS['demand'],
                linewidth=1.4, label='Demand')
        ax.set_ylim(0, y_top)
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
# 2b. SMR fleet mean dispatch by hour of day
# ---------------------------------------------------------------------------

SMR_UNITS = [
    'NUCLEAR_SMR_Herøya',
    'NUCLEAR_SMR_Datacenter',
    'NUCLEAR_SMR_Bamble',
]
SMR_UNIT_MW = 300
# Planned available CF (25-day staggered outage, 8784 leap-year hours).
SMR_AVAILABLE_CF = (8784 - 25 * 24) / 8784


def write_smr_hour_of_day(results_dir: Path) -> None:
    """Mean SMR fleet dispatch by hour of day. Reveals the diurnal economic
    curtailment pattern driven by NO2 spot prices."""
    out_dir = results_dir / "thesis" / "dispatch"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== SMR hour-of-day dispatch ===")

    p = _load_generators_p(results_dir, '3_colocated_smr')
    if p is None:
        print("  [skip] no generators-p for SMR scenario")
        return

    cols = [c for c in SMR_UNITS if c in p.columns]
    if not cols:
        print("  [skip] no SMR columns found in dispatch CSV")
        return

    fleet = p[cols].sum(axis=1)
    by_hod = fleet.groupby(fleet.index.hour).mean()
    cap = SMR_UNIT_MW * len(cols)
    avail_mw = cap * SMR_AVAILABLE_CF

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(by_hod.index, by_hod.values, color=DISPATCH_COLORS['nuclear'],
            linewidth=2.4, marker='o', markersize=5,
            label='SMR fleet mean dispatch')
    ax.axhline(avail_mw, color='#888', linestyle='--', linewidth=1.2,
               label=f'Planned available ({100*SMR_AVAILABLE_CF:.1f}% · {avail_mw:.0f} MW)')
    ax.axhline(cap, color='#444', linestyle=':', linewidth=1.0,
               label=f'Fleet capacity ({cap} MW)')

    ax.set_xlabel('Hour of day')
    ax.set_ylabel('Mean dispatch (MW)')
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(0, cap * 1.05)
    ax.set_title('SMR fleet mean dispatch by hour of day — Co-located SMRs scenario')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(fontsize=9, frameon=False, loc='lower right')
    fig.tight_layout()

    out_path = out_dir / "smr_hour_of_day.png"
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved → {out_path.relative_to(BASE_DIR)}")

    peak_h = int(by_hod.idxmax())
    trough_h = int(by_hod.idxmin())
    print(f"  evening peak:  {by_hod.max():.0f} MW @ hour {peak_h:02d}")
    print(f"  midday trough: {by_hod.min():.0f} MW @ hour {trough_h:02d}")
    print(f"  swing:         {by_hod.max() - by_hod.min():.0f} MW")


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
    bbox: tuple[float, float, float, float] | None = None,
    label_buses: set[str] | None = None,
    label_renames: dict[str, str] | None = None,
    title_suffix: str = '',
    figsize: tuple[float, float] = (6.8, 8.0),
) -> None:
    """Network map with lines colored by annual congestion frequency.

    ``bbox`` is (lon_min, lon_max, lat_min, lat_max) for a zoomed view.
    ``label_buses`` is the set of bus names to annotate with text labels;
    ``label_renames`` optionally maps raw bus names to display strings.
    """
    buses_df, lines_df, links_df, bus_latlon = _load_network_static(results_dir)
    kommune_polys = load_kommune_polys()
    label = SCENARIOS[scenario_key]
    label_renames = label_renames or {}

    flows_path = results_dir / f'lines-p0_{scenario_key}.csv'
    if not flows_path.exists():
        print(f"  [skip] {flows_path.name} not found")
        return
    flows = pd.read_csv(flows_path, index_col=0)
    n_hours = len(flows)

    # Compute congestion frequency + net annual flow direction per line.
    # Net flow direction: sign of the year-integrated signed flow. Positive
    # means net energy went from bus0 → bus1; negative means bus1 → bus0.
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
            net_signed_flow = float(flows[line_name].sum())
        else:
            pct_above_90 = 0
            pct_above_70 = 0
            net_signed_flow = 0.0

        line_data[line_name] = {
            'bus0': bus0, 'bus1': bus1, 's_nom': s_nom, 'voltage': v,
            'pct_above_90': pct_above_90, 'pct_above_70': pct_above_70,
            'net_flow': net_signed_flow,
        }

    # --- Figure ---
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.set_facecolor('#F5F5F5')

    if bbox is not None:
        lon_min, lon_max, lat_min, lat_max = bbox
        mean_lat = 0.5 * (lat_min + lat_max)
    else:
        lon_min = lon_max = lat_min = lat_max = None
        mean_lat = np.mean([lat for lat, lon in bus_latlon.values()])
    lon_correction = np.cos(np.deg2rad(mean_lat))
    if lon_correction <= 0 or np.isnan(lon_correction):
        lon_correction = np.cos(np.deg2rad(59.5))
    ax.set_aspect(1.0 / lon_correction)
    if bbox is not None:
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)

    # Kommune boundaries — only label kommuner whose centroid sits inside the
    # plotted extent so zoom views don't drift in stray distant labels.
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                edgecolor='#BDBDBD', linewidth=0.5, zorder=1)
        cx, cy = np.mean(km['lons']), np.mean(km['lats'])
        in_view = (
            bbox is None or
            (lon_min < cx < lon_max and lat_min < cy < lat_max)
        )
        if in_view:
            ax.text(cx, cy, km['name'], fontsize=5.5, ha='center', va='center',
                    color='#999999', fontstyle='italic', zorder=2)

    # Arrow size scales with axis extent so arrows are visible at both the
    # full-Telemark and Grenland-zoom levels without manual tuning.
    if bbox is not None:
        axis_span = max(lon_max - lon_min, (lat_max - lat_min) * lon_correction)
    else:
        lats_all = [lat for lat, _ in bus_latlon.values()]
        lons_all = [lon for _, lon in bus_latlon.values()]
        axis_span = max(max(lons_all) - min(lons_all),
                        (max(lats_all) - min(lats_all)) * lon_correction)
    arrow_step = axis_span * 0.022  # along-line offset producing each arrow

    # Draw lines colored by congestion frequency, with a flow-direction arrow.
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

        # Flow-direction arrow at line midpoint, pointing in the net annual
        # flow direction. Suppress for very lightly-loaded lines so the map
        # stays uncluttered in regions where direction is meaningless.
        if pct70 < 0.01 and pct90 < 0.01:
            continue
        net_flow = ld['net_flow']
        if net_flow >= 0:
            sx, sy, ex, ey = lon0, lat0, lon1, lat1
        else:
            sx, sy, ex, ey = lon1, lat1, lon0, lat0
        dx, dy = ex - sx, ey - sy
        seg = math.hypot(dx, dy)
        if seg < 1e-9:
            continue
        ux, uy = dx / seg, dy / seg
        mid_x = 0.5 * (sx + ex)
        mid_y = 0.5 * (sy + ey)
        tail_x = mid_x - 0.5 * arrow_step * ux
        tail_y = mid_y - 0.5 * arrow_step * uy
        head_x = mid_x + 0.5 * arrow_step * ux
        head_y = mid_y + 0.5 * arrow_step * uy
        ax.annotate(
            '', xy=(head_x, head_y), xytext=(tail_x, tail_y),
            arrowprops=dict(arrowstyle='-|>', color='#212121',
                            lw=0.9, mutation_scale=10,
                            alpha=0.85, shrinkA=0, shrinkB=0),
            zorder=4,
        )

    # Transformer links
    for _, row in links_df.iterrows():
        bus0, bus1 = row['bus0'], row['bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                    linewidth=0.4, linestyle='--', alpha=0.3, zorder=2)

    # Bus markers
    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=3,
                    markeredgecolor='white', markeredgewidth=0.2,
                    alpha=0.5, zorder=5)
        else:
            ax.plot(lon, lat, 's', color='#212121', markersize=3.5,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)

    # Optional substation labels for zoomed views.
    if label_buses:
        for bus in label_buses:
            if bus not in bus_latlon:
                continue
            lat, lon = bus_latlon[bus]
            if bbox is not None and not (lon_min < lon < lon_max
                                          and lat_min < lat < lat_max):
                continue
            txt = label_renames.get(bus, bus)
            ax.annotate(
                txt, (lon, lat),
                xytext=(4, 4), textcoords='offset points',
                fontsize=7, fontweight='bold', color='#212121',
                bbox=dict(boxstyle='round,pad=0.18', facecolor='white',
                          edgecolor='#BDBDBD', linewidth=0.4, alpha=0.85),
                zorder=6,
            )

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
    ax.legend(handles=legend_elements, loc='lower left', fontsize=9,
              framealpha=0.95, edgecolor='#CCCCCC',
              title='Congestion frequency (8,784 hours)', title_fontsize=10,
              handletextpad=0.6, borderpad=0.5, labelspacing=0.4)

    title_main = f'Congestion frequency — {label} ({grid_label} grid)'
    if title_suffix:
        title_main = f'{title_main} — {title_suffix}'
    ax.set_title(title_main, fontsize=12, fontweight='bold', pad=8)
    ax.set_xlabel('Longitude', fontsize=11)
    ax.set_ylabel('Latitude', fontsize=11)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


GRENLAND_ZOOM_LABEL_BUSES = {
    'Herøya_3_300', 'Herøya_3_132', 'Herøy_300', 'Herøy_132',
    'Herøya_1_132', 'Herøya_2_132', 'Herøya_4_132',
    'Knardalstrand_132', 'Roligheten_132',
    'Porsgrunn_132', 'Porsgrunn_300',
    'Grenland_132', 'Grenland_420', 'Rød_132', 'Rød_300', 'Rød_420',
    'Gromstul_132', 'Bamble', 'Bamble_300', 'Brevik', 'Brevik_24kV',
    'Langesund', 'Myrene', 'Hovholt_132', 'Hovholt_300',
    'RØNNINGEN_TRANSFORMATORSTASJON',
}

GRENLAND_ZOOM_RENAMES = {
    'RØNNINGEN_TRANSFORMATORSTASJON': 'Rønningen',
    'Herøya_3_300': 'Herøya 3 (300)',
    'Herøya_3_132': 'Herøya 3 (132)',
    'Herøya_1_132': 'Herøya 1',
    'Herøya_2_132': 'Herøya 2',
    'Herøya_4_132': 'Herøya 4',
    'Herøy_300':    'Herøy (300)',
    'Herøy_132':    'Herøy (132)',
    'Porsgrunn_300': 'Porsgrunn (300)',
    'Porsgrunn_132': 'Porsgrunn (132)',
    'Grenland_420': 'Grenland (420)',
    'Grenland_132': 'Grenland (132)',
    'Rød_420': 'Rød (420)',
    'Rød_300': 'Rød (300)',
    'Rød_132': 'Rød (132)',
    'Bamble_300': 'Bamble (300)',
    'Hovholt_300': 'Hovholt (300)',
    'Hovholt_132': 'Hovholt (132)',
    'Knardalstrand_132': 'Knardalstrand',
    'Roligheten_132':    'Roligheten',
    'Gromstul_132':      'Gromstul',
    'Myrene':            'Myrene',
    'Brevik_24kV':       'Brevik (24 kV)',
}


def write_congestion_maps(grid_label: str, results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "congestion"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Congestion maps — {grid_label} grid ===")

    # Full-Telemark view (one per scenario)
    for key in SCENARIOS:
        out_path = out_dir / f"congestion_map_{key}_{grid_label}.png"
        _plot_congestion_heatmap(results_dir, key, grid_label, out_path)
        print(f"  saved → {out_path.relative_to(BASE_DIR)}")

    # Grenland zoom (one per scenario) with substation labels.
    _, _, _, bus_latlon = _load_network_static(results_dir)
    grenland_bbox = _zoom_bbox(bus_latlon, GRENLAND_BUSES,
                               pad_lat=0.06, pad_lon=0.08)
    for key in SCENARIOS:
        out_path = out_dir / f"congestion_map_grenland_{key}_{grid_label}.png"
        _plot_congestion_heatmap(
            results_dir, key, grid_label, out_path,
            bbox=grenland_bbox,
            label_buses=GRENLAND_ZOOM_LABEL_BUSES,
            label_renames=GRENLAND_ZOOM_RENAMES,
            title_suffix='Grenland zoom',
            figsize=(7.0, 7.0),
        )
        print(f"  saved → {out_path.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 3a2. Congested transmission corridors — selected from the congestion-
#      frequency maps. Each corridor is a named list of constituent line
#      names. Tier 1 = >90% loading in >=10% of hours (in >=1 scenario);
#      Tier 2 = >90% loading in 1-10% of hours.
# ---------------------------------------------------------------------------

TELEMARK_CORRIDORS = {
    'current': {
        'Rød–Porsgrunn (300 kV)':       (['Rød - Porsgrunn'], 1),
        'Tokke–Flatin–Rød (300 kV)':    (['Tokke - T_Flatin (Rød)',
                                          'T_Flatin - Rød'], 1),
        'Rød–Grenland–Bamble (420 kV)': (['Grenland - Rød',
                                          'Bamble - Grenland'], 1),
        'Bamble–Arendal (420 kV)':      (['Arendal - Bamble'], 1),
        'Rød–Tveiten (300 kV)':         (['Rod_Tveiten_300'], 1),
        'Rød–Hasle (420 kV)':           (['Rød - Hasle'], 1),
        'Rød–Holen (420 kV)':           (['Holen - Rød'], 2),
        'Rjukan transit (420 kV)':      (['Kvilldal - Rjukan',
                                          'Rjukan - Sylling'], 2),
    },
    'future': {
        'Rød–Tveiten (420 kV, upgraded)': (['Rod_Tveiten_300'], 1),
        'Rød–Hasle (420 kV)':             (['Rød - Hasle'], 1),
        'Rød–Porsgrunn (420 kV)':         (['Rød - Porsgrunn'], 1),
        'Rjukan transit (420 kV)':        (['Kvilldal - Rjukan',
                                            'Rjukan - Sylling'], 2),
        'Reskjem–Rød (420 kV)':           (['Reskjem_Rød_420_future'], 2),
    },
}

# Pairs of lines drawn offset from one another so visually-overlapping
# corridors out of the same substation stay distinguishable on the map.
# Each entry is (group_a_lines, group_b_lines); the two groups are shifted
# to opposite sides of their common axis.
CORRIDOR_OFFSET_GROUPS = [
    (['Rod_Tveiten_300'], ['Rød - Hasle']),  # Rød–Tveiten vs Rød–EXT_Rød
]
CORRIDOR_OFFSET_DEG = 0.016  # just enough to separate near-collinear lines

# A corridor counts as congested in a grid if its worst-scenario share of
# hours above 90 % loading reaches this threshold; otherwise it is faded.
CORRIDOR_CONGESTED_MIN_PCT = 1.0

# Clean display names for corridor-endpoint buses.
CORRIDOR_BUS_LABELS = {
    'Rød_300': 'Rød', 'Rød_420': 'Rød',
    'Porsgrunn_300': 'Porsgrunn', 'Porsgrunn_420': 'Porsgrunn',
    'Tokke': 'Tokke', 'Tokke_420': 'Tokke', 'Flatin': 'Flatin',
    'Grenland_420': 'Grenland', 'Bamble': 'Bamble',
    'Rjukan_420': 'Rjukan', 'Reskjem_420': 'Reskjem',
    'EXT_Arendal': '→ Arendal', 'EXT_Tveiten': '→ Tveiten',
    'EXT_Rød': '→ Hasle', 'EXT_Holen': '→ Holen',
    'EXT_Rjukan': '→ Kvilldal', 'EXT_Sylling': '→ Sylling',
}


def _corridor_offset_shifts(endpoints: dict, bus_latlon: dict,
                            offset_deg: float) -> dict:
    """Return {line_name: (dlat, dlon)} shift vectors so each offset group's
    two sub-groups sit on opposite sides of a single common perpendicular
    axis (robust to bus0/bus1 ordering differing between the two lines)."""
    shifts: dict[str, tuple[float, float]] = {}
    for grp_a, grp_b in CORRIDOR_OFFSET_GROUPS:
        ref = None
        for ln in grp_a + grp_b:
            if ln in endpoints:
                b0, b1 = endpoints[ln]
                if b0 in bus_latlon and b1 in bus_latlon:
                    ref = (bus_latlon[b0], bus_latlon[b1])
                    break
        if ref is None:
            continue
        (lat0, lon0), (lat1, lon1) = ref
        dlat, dlon = lat1 - lat0, lon1 - lon0
        seg = math.hypot(dlat, dlon)
        if seg < 1e-9:
            continue
        perp_lat, perp_lon = -dlon / seg, dlat / seg
        for ln in grp_a:
            shifts[ln] = (-offset_deg * perp_lat, -offset_deg * perp_lon)
        for ln in grp_b:
            shifts[ln] = (+offset_deg * perp_lat, +offset_deg * perp_lon)
    return shifts


def _corridor_congestion_pct(results_dir: Path,
                             corridor_lines: list[str]) -> dict[str, float]:
    """Return {scenario_key: % of hours where the corridor's loading exceeds
    90 %}. Corridor loading per hour = max loading across constituent
    segments (a corridor is constrained when any segment is)."""
    out: dict[str, float] = {}
    for key in SCENARIOS:
        lp = _loading_pct(results_dir, key)
        if lp is None:
            continue
        cols = [l for l in corridor_lines if l in lp.columns]
        if not cols:
            out[key] = 0.0
            continue
        corridor_load = lp[cols].max(axis=1)
        out[key] = float((corridor_load >= 90).sum() / len(corridor_load) * 100)
    return out


def write_corridor_highlight_map(grid_label: str, results_dir: Path) -> None:
    """One PNG per grid: the Telemark network with the selected transmission
    corridors highlighted in a single colour, the rest of the grid faded to
    context. Corridors that are not congested in this grid (worst-scenario
    >90 % share below the threshold) are themselves faded — so in the future
    grid the upgraded Rød–Tveiten line shows up faded while Rød–EXT_Rød,
    drawn offset beside it, stays solid."""
    out_dir = results_dir / "thesis" / "congestion"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Corridor highlight map — {grid_label} grid ===")

    corridors = TELEMARK_CORRIDORS[grid_label]
    buses_df, lines_df, links_df, bus_latlon = _load_network_static(results_dir)
    kommune_polys = load_kommune_polys()
    endpoints = {row['line']: (row['bus0'], row['bus1'])
                 for _, row in lines_df.iterrows()}
    shifts = _corridor_offset_shifts(endpoints, bus_latlon, CORRIDOR_OFFSET_DEG)

    HIGHLIGHT = '#C62828'  # single highlight colour for congested corridors

    fig, ax = plt.subplots(figsize=(6.8, 8.0))
    ax.set_facecolor('#F5F5F5')
    mean_lat = np.mean([lat for lat, lon in bus_latlon.values()])
    lon_corr = np.cos(np.deg2rad(mean_lat))
    if lon_corr <= 0 or np.isnan(lon_corr):
        lon_corr = np.cos(np.deg2rad(59.5))
    ax.set_aspect(1.0 / lon_corr)

    # Kommune polygons (context).
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                edgecolor='#BDBDBD', linewidth=0.5, zorder=1)

    # All lines faded to grey context — skip offset-group lines so they are
    # only drawn once, at their shifted position, in the corridor loop below.
    offset_lines = set(shifts.keys())
    for _, row in lines_df.iterrows():
        if row['line'] in offset_lines:
            continue
        b0, b1 = row['bus0'], row['bus1']
        if b0 in bus_latlon and b1 in bus_latlon:
            lat0, lon0 = bus_latlon[b0]
            lat1, lon1 = bus_latlon[b1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#BBBBBB',
                    linewidth=0.8, alpha=0.6, zorder=2, solid_capstyle='round')
    for _, row in links_df.iterrows():
        b0, b1 = row['bus0'], row['bus1']
        if b0 in bus_latlon and b1 in bus_latlon:
            lat0, lon0 = bus_latlon[b0]
            lat1, lon1 = bus_latlon[b1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#CCCCCC',
                    linewidth=0.4, linestyle='--', alpha=0.4, zorder=2)

    # Highlighted corridors — single colour where congested; corridors not
    # congested in this grid are drawn in the plain grey context style (the
    # offset still applies, so an upgraded line stays visible beside the
    # congested neighbour it used to overlap).
    endpoint_buses = set()
    for cname, (clines, tier) in corridors.items():
        cong = _corridor_congestion_pct(results_dir, clines)
        worst = max(cong.values()) if cong else 0.0
        is_congested = worst >= CORRIDOR_CONGESTED_MIN_PCT
        for ln in clines:
            if ln not in endpoints:
                continue
            b0, b1 = endpoints[ln]
            if b0 not in bus_latlon or b1 not in bus_latlon:
                continue
            endpoint_buses.update([b0, b1])
            lat0, lon0 = bus_latlon[b0]
            lat1, lon1 = bus_latlon[b1]
            dlat, dlon = shifts.get(ln, (0.0, 0.0))
            xs = [lon0 + dlon, lon1 + dlon]
            ys = [lat0 + dlat, lat1 + dlat]
            if is_congested:
                lw = 3.6 if tier == 1 else 2.4
                ax.plot(xs, ys, color=HIGHLIGHT, linewidth=lw, alpha=0.95,
                        zorder=4, solid_capstyle='round')
            else:
                ax.plot(xs, ys, color='#BBBBBB', linewidth=0.8, alpha=0.6,
                        zorder=2, solid_capstyle='round')

    # Bus markers; EXT buses as triangles.
    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3,
                    alpha=0.75, zorder=5)
        else:
            ax.plot(lon, lat, 's', color='#212121', markersize=3,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)

    # Label corridor-endpoint buses only.
    labelled = set()
    for bus in endpoint_buses:
        txt = CORRIDOR_BUS_LABELS.get(bus)
        if not txt or txt in labelled or bus not in bus_latlon:
            continue
        labelled.add(txt)
        lat, lon = bus_latlon[bus]
        ax.annotate(txt, (lon, lat), xytext=(4, 4),
                    textcoords='offset points', fontsize=8,
                    fontweight='bold', color='#212121',
                    bbox=dict(boxstyle='round,pad=0.18', facecolor='white',
                              edgecolor='#BDBDBD', linewidth=0.4, alpha=0.85),
                    zorder=6)

    legend_handles = [
        mlines.Line2D([], [], color=HIGHLIGHT, linewidth=3.4,
                      label='Congested corridor'),
    ]
    ax.legend(handles=legend_handles, loc='lower left', fontsize=9,
              framealpha=0.95, edgecolor='#CCCCCC',
              handletextpad=0.6, labelspacing=0.4)
    ax.set_title(f'Congested transmission corridors — {grid_label} grid',
                 fontsize=12, fontweight='bold', pad=8)
    ax.set_xlabel('Longitude', fontsize=11)
    ax.set_ylabel('Latitude', fontsize=11)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    out_path = out_dir / f"corridor_highlight_map_{grid_label}.png"
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved → {out_path.relative_to(BASE_DIR)}")


def write_corridor_ldc(grid_label: str, results_dir: Path) -> None:
    """One PNG per grid: load duration curve of each congested corridor,
    collapsed across the four scenarios. Per corridor the four scenario LDCs
    (corridor loading = max across constituent segments, sorted descending)
    are averaged point-wise into a mean LDC; a shaded band spans the
    scenario min–max at each point. A dashed line marks the 90 % threshold
    used in the corridor congestion tables. Corridors not congested in any
    scenario are omitted, so the curve set matches the tables."""
    out_dir = results_dir / "thesis" / "congestion"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Corridor LDC — {grid_label} grid ===")

    corridors = TELEMARK_CORRIDORS[grid_label]
    loading_by_scen = {}
    for key in SCENARIOS:
        lp = _loading_pct(results_dir, key)
        if lp is not None:
            loading_by_scen[key] = lp

    # Keep only corridors congested in >=1 scenario; sort worst-first so the
    # legend order matches the corridor congestion table.
    items = []
    for cname, (clines, _tier) in corridors.items():
        cong = _corridor_congestion_pct(results_dir, clines)
        worst = max(cong.values()) if cong else 0.0
        if worst < CORRIDOR_CONGESTED_MIN_PCT:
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
            scen_ldcs.append(np.sort(corridor_load)[::-1])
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
    # Legend inside the axes, auto-placed to avoid overlapping the curves.
    ax.legend(loc='best', fontsize=8, frameon=True, framealpha=0.95,
              edgecolor='#CCCCCC', handletextpad=0.6, labelspacing=0.35,
              title='Corridor', title_fontsize=8.5)
    fig.tight_layout()
    out_path = out_dir / f"corridor_ldc_{grid_label}.png"
    fig.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved → {out_path.relative_to(BASE_DIR)}  ({len(items)} corridors)")


# ---------------------------------------------------------------------------
# 3b. Case study — Rod–Gromstul cable loading duration curve
# ---------------------------------------------------------------------------

GROMSTUL_CABLE = 'Rod_Gromstul_132_1'  # parallel cable carries identical share


def write_gromstul_duration_curve(grid_label: str, results_dir: Path) -> None:
    """Loading duration curve on the Rod-Gromstul 132 kV cable, 4 scenarios
    overlaid. One figure per grid (current/future)."""
    out_dir = results_dir / "thesis" / "case_studies"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Gromstul cable duration curve — {grid_label} grid ===")

    snom_series = _load_line_snom(results_dir)
    if GROMSTUL_CABLE not in snom_series.index:
        print(f"  [skip] {GROMSTUL_CABLE} not in network_lines")
        return
    snom = snom_series[GROMSTUL_CABLE]

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    # Skip base case — base-case loading is upstream-hydro transit through
    # TINNESGATA→Gromstul→Rød, not datacenter supply, so it muddies the
    # case-study message. Addressed in the prose instead.
    for key, label in SCENARIOS.items():
        if key == '1_base':
            continue
        flows = _load_line_flows(results_dir, key)
        if flows is None or GROMSTUL_CABLE not in flows.columns:
            continue
        hourly = 100 * flows[GROMSTUL_CABLE].abs() / snom
        # Daily mean before sorting — smooths hourly variation while
        # preserving the SMR-outage operational regimes.
        daily = hourly.resample('1D').mean()
        loading = daily.sort_values(ascending=False)
        x_pct = np.linspace(0, 100, len(loading))
        ax.plot(x_pct, loading.values,
                color=SCENARIO_COLORS.get(key, '#444'),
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

    out_path = out_dir / f"gromstul_duration_curve_{grid_label}.png"
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved → {out_path.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 3b2. Case study — Herøya peninsula loading duration curves
# ---------------------------------------------------------------------------

HEROYA_DURATION_CABLES = [
    # Each entry: (line_name_in_data, file_slug, voltage_label_template).
    # The {hv} placeholder is filled in with 300 (current grid) or 420
    # (future grid) at render time so the title matches the upgrade.
    # The 132 kV path duration curve is intentionally omitted: that path
    # is hard-capped at s_max_pu = 0.10 (operator-confirmed reserve role),
    # so its loading is a near-flat 10 % line with no useful information.
    ('Porsgrunn - Herøya',          'porsgrunn_heroya_300',
     'Porsgrunn–Herøya {hv} kV path'),
]


def write_heroya_duration_curves(grid_label: str, results_dir: Path) -> None:
    """One loading duration curve per Herøya peninsula cable, all four
    scenarios overlaid. Daily mean of |signed flow| / s_nom."""
    out_dir = results_dir / "thesis" / "case_studies"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Herøya cable duration curves — {grid_label} grid ===")

    # Voltage label for the upper-voltage path: 300 kV in current grid,
    # 420 kV in future grid (after the inner Grenland upgrade).
    hv_label = '420' if grid_label == 'future' else '300'

    snom_series = _load_line_snom(results_dir)
    for cable_name, slug, title_template in HEROYA_DURATION_CABLES:
        title_label = title_template.format(hv=hv_label)
        if cable_name not in snom_series.index:
            print(f"  [skip] {cable_name} not in network_lines")
            continue
        snom = snom_series[cable_name]

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        for key, label in SCENARIOS.items():
            flows = _load_line_flows(results_dir, key)
            if flows is None or cable_name not in flows.columns:
                continue
            hourly = 100 * flows[cable_name].abs() / snom
            daily = hourly.resample('1D').mean()
            loading = daily.sort_values(ascending=False)
            x_pct = np.linspace(0, 100, len(loading))
            ax.plot(x_pct, loading.values,
                    color=SCENARIO_COLORS.get(key, '#444'),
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

        out_path = out_dir / f"heroya_duration_{slug}_{grid_label}.png"
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved → {out_path.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 3c2. Case study — Bamble area peak/low demand-hour snapshots
# ---------------------------------------------------------------------------

# Bamble bbox: Grenland_132/420 in the upper-left corner, Brevik_132 on
# the right edge, Bamble_420 near the bottom edge. Captures the full
# Bamble industrial-supply path from Grenland down through Rønningen.
BAMBLE_SNAPSHOT_BBOX = (59.030, 59.135, 9.465, 9.700)

# Bamble industry peak / minimum hours, both filtered to hours where all
# three SMRs and the Large Nuclear unit are running. Demand profile is
# scenario-independent (only Porsgrunn industry is scaled by IncDem).
BAMBLE_SNAPSHOT_HOURS = {
    '1_base':              {'peak': pd.Timestamp('2024-02-08 16:00:00'),
                            'low':  pd.Timestamp('2024-07-27 12:00:00')},
    '2_increased_demand':  {'peak': pd.Timestamp('2024-02-08 16:00:00'),
                            'low':  pd.Timestamp('2024-07-27 12:00:00')},
    '3_colocated_smr':     {'peak': pd.Timestamp('2024-02-08 16:00:00'),
                            'low':  pd.Timestamp('2024-07-27 12:00:00')},
    '4_large_nuclear':     {'peak': pd.Timestamp('2024-02-08 16:00:00'),
                            'low':  pd.Timestamp('2024-07-27 12:00:00')},
}

BAMBLE_PARALLEL_PAIRS = [
    ('Bolvik - Rafnes del 1',  'Bolvik - Rafnes del 2'),
    ('Hovholt - Brevik 1',     'Hovholt - Brevik 2'),
    ('Porsgrunn - Hovholt 1',  'Porsgrunn - Hovholt 2'),
]
BAMBLE_OFFSET_DEG = 0.0010

# Substations to label on the map; long PyPSA names rewritten cleanly.
BAMBLE_STATION_DISPLAY = {
    'RØNNINGEN_TRANSFORMATORSTASJON': 'Rønningen',
}
BAMBLE_LABEL_BUSES = {
    'Bamble', 'Bamble_300', 'Brevik', 'Hovholt_132', 'Hovholt_300',
    'RØNNINGEN_TRANSFORMATORSTASJON', 'Langesund', 'Porsgrunn_132',
    'Porsgrunn_300',
}


def _bamble_offset_sign(line_name: str) -> int:
    for first, second in BAMBLE_PARALLEL_PAIRS:
        if line_name == first:
            return -1
        if line_name == second:
            return +1
    return 0


def _apply_bamble_offset(lat0, lon0, lat1, lon1, sign):
    if sign == 0:
        return lat0, lon0, lat1, lon1
    dlat, dlon = lat1 - lat0, lon1 - lon0
    seg = math.hypot(dlat, dlon)
    if seg < 1e-9:
        return lat0, lon0, lat1, lon1
    off_lat = sign * BAMBLE_OFFSET_DEG * (-dlon / seg)
    off_lon = sign * BAMBLE_OFFSET_DEG * (dlat / seg)
    return lat0 + off_lat, lon0 + off_lon, lat1 + off_lat, lon1 + off_lon


def write_bamble_snapshot_maps(grid_label: str, results_dir: Path) -> None:
    """Snapshot line-loading maps of the Bamble area at the local industry
    peak/low demand hours. One PNG per (scenario, hour). Both hours filtered
    so all three SMRs and the Large Nuclear unit are running."""
    from matplotlib.patches import FancyArrowPatch

    out_dir = results_dir / "thesis" / "case_studies"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Bamble snapshot maps — {grid_label} grid ===")

    buses_df, lines_df, links_df, bus_latlon = _load_network_static(results_dir)
    kommune_polys = load_kommune_polys()
    snom_series = _load_line_snom(results_dir)
    lat_min, lat_max, lon_min, lon_max = BAMBLE_SNAPSHOT_BBOX

    scen_short = {
        '1_base':              'base',
        '2_increased_demand':  'incdem',
        '3_colocated_smr':     'smr',
        '4_large_nuclear':     'ln',
    }

    for scen_key, scen_label in SCENARIOS.items():
        flows = _load_line_flows(results_dir, scen_key)
        if flows is None:
            continue
        for hour_key, snap_dt in BAMBLE_SNAPSHOT_HOURS[scen_key].items():
            if snap_dt not in flows.index:
                print(f"  [skip] {scen_key} hour {snap_dt} not in index")
                continue

            fig, ax = plt.subplots(figsize=(9, 9))
            ax.set_facecolor('#F5F5F5')
            mean_lat = (lat_min + lat_max) / 2
            ax.set_aspect(1.0 / math.cos(math.radians(mean_lat)))

            for km in kommune_polys:
                ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                        edgecolor='#BDBDBD', linewidth=0.5, zorder=1)

            for _, row in lines_df.iterrows():
                line_name = row['line']
                bus0, bus1 = row['bus0'], row['bus1']
                if bus0 not in bus_latlon or bus1 not in bus_latlon:
                    continue
                lat0, lon0 = bus_latlon[bus0]
                lat1, lon1 = bus_latlon[bus1]
                snom = row['s_nom']
                v = VOLTAGE_MAP.get(int(snom), 132)
                base_w = VOLTAGE_WIDTHS.get(v, 1.0)
                p0 = flows.loc[snap_dt, line_name] if line_name in flows.columns else 0.0
                loading = abs(p0) / snom if snom > 0 else 0.0
                color, lw, alpha = _loading_style(loading, base_w)
                sign = _bamble_offset_sign(line_name)
                lat0o, lon0o, lat1o, lon1o = _apply_bamble_offset(lat0, lon0, lat1, lon1, sign)
                ax.plot([lon0o, lon1o], [lat0o, lat1o], color=color,
                        linewidth=lw, alpha=alpha, zorder=3,
                        solid_capstyle='round')

                if loading >= 0.15 and abs(p0) > 1e-6:
                    if p0 > 0:
                        s_lon, s_lat, e_lon, e_lat = lon0o, lat0o, lon1o, lat1o
                    else:
                        s_lon, s_lat, e_lon, e_lat = lon1o, lat1o, lon0o, lat0o
                    dx, dy = e_lon - s_lon, e_lat - s_lat
                    seg = math.hypot(dx, dy)
                    if seg < 1e-9:
                        continue
                    ux, uy = dx / seg, dy / seg
                    arrow_len = min(0.012, 0.22 * seg)
                    half = 0.5 * arrow_len
                    mid_lon = 0.5 * (s_lon + e_lon)
                    mid_lat = 0.5 * (s_lat + e_lat)
                    arrow = FancyArrowPatch(
                        (mid_lon - ux * half, mid_lat - uy * half),
                        (mid_lon + ux * half, mid_lat + uy * half),
                        arrowstyle='-|>', mutation_scale=10,
                        linewidth=1.0, color='#4A4A4A', alpha=0.8,
                        zorder=8, shrinkA=0, shrinkB=0, clip_on=True)
                    ax.add_patch(arrow)

            for _, row in links_df.iterrows():
                bus0, bus1 = row['bus0'], row['bus1']
                if bus0 in bus_latlon and bus1 in bus_latlon:
                    lat0, lon0 = bus_latlon[bus0]
                    lat1, lon1 = bus_latlon[bus1]
                    ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                            linewidth=0.4, linestyle='--', alpha=0.4, zorder=2)

            labeled = set()
            for bus, (lat, lon) in bus_latlon.items():
                if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
                    continue
                ax.plot(lon, lat, 's', color='#212121', markersize=5,
                        markeredgecolor='white', markeredgewidth=0.4, zorder=5)
                if bus not in BAMBLE_LABEL_BUSES:
                    continue
                display = BAMBLE_STATION_DISPLAY.get(
                    bus, re.sub(r'_(420|300|145|132|66)$', '', bus))
                if display in labeled:
                    continue
                labeled.add(display)
                ax.annotate(display, (lon, lat),
                            fontsize=8, fontweight='bold', color='#212121',
                            textcoords='offset points', xytext=(6, -7),
                            bbox=dict(boxstyle='round,pad=0.2',
                                      facecolor='white', edgecolor='#AAAAAA',
                                      alpha=0.9),
                            zorder=9)

            legend_elements = [
                mlines.Line2D([], [], color='#A5D6A7', lw=1.5, label='< 20%'),
                mlines.Line2D([], [], color='#4CAF50', lw=2.0, label='20–50%'),
                mlines.Line2D([], [], color='#F9A825', lw=2.5, label='50–70%'),
                mlines.Line2D([], [], color='#EF6C00', lw=3.0, label='70–90%'),
                mlines.Line2D([], [], color='#C62828', lw=3.5, label='> 90%'),
                mlines.Line2D([], [], color='#4A4A4A', lw=1.0, marker='>',
                              markersize=5, label='Power flow direction'),
                mlines.Line2D([], [], marker='s', color='w',
                              markerfacecolor='#212121', markersize=5,
                              label='Station'),
            ]
            ax.legend(handles=legend_elements, loc='lower left', fontsize=8,
                      framealpha=0.95, edgecolor='#CCCCCC',
                      title='Line loading', title_fontsize=8.5)

            snap_str = snap_dt.strftime('%Y-%m-%d %H:%M')
            ax.set_title(f'Bamble — Line Loading\n{scen_label} — {snap_str}',
                         fontsize=12, fontweight='bold', pad=10)
            ax.set_xlabel('Longitude', fontsize=9)
            ax.set_ylabel('Latitude', fontsize=9)
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)
            ax.tick_params(labelsize=8)
            fig.tight_layout()

            out_path = out_dir / (
                f"bamble_snapshot_{scen_short[scen_key]}_{hour_key}_{grid_label}.png"
            )
            fig.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  saved → {out_path.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 3c1. Case study — Bamble area loading duration curves
# ---------------------------------------------------------------------------

BAMBLE_DURATION_CABLES = [
    ('Bolvik - Rafnes del 1', 'grenland_rønningen_132',
     'Grenland–Rønningen 132 kV path'),
    ('Brevik - Rafnes',       'rønningen_brevik_132',
     'Rønningen–Brevik 132 kV path'),
    ('Hovholt - Brevik 1',    'brevik_hovholt_132',
     'Brevik–Hovholt 132 kV path'),
]


def write_bamble_duration_curves(grid_label: str, results_dir: Path) -> None:
    """One loading duration curve per Bamble-area regional cable, all four
    scenarios overlaid. Daily mean of |signed flow| / s_nom."""
    out_dir = results_dir / "thesis" / "case_studies"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Bamble cable duration curves — {grid_label} grid ===")

    snom_series = _load_line_snom(results_dir)
    for cable_name, slug, title_label in BAMBLE_DURATION_CABLES:
        if cable_name not in snom_series.index:
            print(f"  [skip] {cable_name} not in network_lines")
            continue
        snom = snom_series[cable_name]

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        for key, label in SCENARIOS.items():
            flows = _load_line_flows(results_dir, key)
            if flows is None or cable_name not in flows.columns:
                continue
            hourly = 100 * flows[cable_name].abs() / snom
            daily = hourly.resample('1D').mean()
            loading = daily.sort_values(ascending=False)
            x_pct = np.linspace(0, 100, len(loading))
            ax.plot(x_pct, loading.values,
                    color=SCENARIO_COLORS.get(key, '#444'),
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

        out_path = out_dir / f"bamble_duration_{slug}_{grid_label}.png"
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved → {out_path.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 3b3. Case study — Herøya peninsula peak/low demand-hour snapshots
# ---------------------------------------------------------------------------

# Tight peninsula bbox extended east to include Porsgrunn station; west edge
# stops short of Bolvik so the peninsula detail isn't lost.
HEROYA_SNAPSHOT_BBOX = (59.110, 59.135, 9.605, 9.690)  # lat_min, lat_max, lon_min, lon_max

# Snapshot hours per scenario. Peak demand hour (Mar 9 19:00) is identical
# across scenarios (uniform Porsgrunn-industry scaling). Low hour is the
# annual industry minimum (Jun 26 13:00, 111 MW) for Base / IncDem / SMR
# — at this hour all three SMRs are running. The Large-Nuclear scenario
# uses a different low hour because the Rød reactor is in outage on Jun
# 26; Jul 18 06:00 is the lowest demand hour at which the LN reactor is
# at full output (113 MW, 1000 MW LN).
HEROYA_SNAPSHOT_HOURS = {
    '1_base': {
        'peak': pd.Timestamp('2024-03-09 19:00:00'),
        'low':  pd.Timestamp('2024-06-26 13:00:00'),
    },
    '2_increased_demand': {
        'peak': pd.Timestamp('2024-03-09 19:00:00'),
        'low':  pd.Timestamp('2024-06-26 13:00:00'),
    },
    '3_colocated_smr': {
        'peak': pd.Timestamp('2024-03-09 19:00:00'),
        'low':  pd.Timestamp('2024-06-26 13:00:00'),
    },
    '4_large_nuclear': {
        'peak': pd.Timestamp('2024-03-09 19:00:00'),
        'low':  pd.Timestamp('2024-07-18 06:00:00'),
    },
}

# Parallel cable pairs to render with a small perpendicular offset so both
# are visible. (first, second) — the second is offset upward (+), the first
# downward (-). For 300/132 kV pairs the 300 kV stays on the original path.
HEROYA_PARALLEL_PAIRS = [
    ('Porsgrunn - Muffehus(Herøy)', 'Porsgrunn - Herøya'),
    ('Heroy_Heroya3_132_cable',     'Heroy_Heroya3_cable'),
    ('Bolvik -Knardalstrand 1.',    'Bolvik -Knardalstrand 2.'),
]
HEROYA_OFFSET_DEG = 0.0007


def _heroya_offset_sign(line_name: str) -> int:
    for first, second in HEROYA_PARALLEL_PAIRS:
        if line_name == first:
            return -1
        if line_name == second:
            return +1
    return 0


def _loading_style(loading: float, base_width: float):
    if loading >= 0.9:
        return '#C62828', base_width * 2.5, 0.9
    if loading >= 0.7:
        return '#EF6C00', base_width * 1.8, 0.8
    if loading >= 0.5:
        return '#F9A825', base_width * 1.4, 0.7
    if loading >= 0.2:
        return '#4CAF50', base_width * 1.0, 0.6
    return '#A5D6A7', base_width * 0.7, 0.4


def _apply_perp_offset(lat0, lon0, lat1, lon1, sign):
    if sign == 0:
        return lat0, lon0, lat1, lon1
    dlat, dlon = lat1 - lat0, lon1 - lon0
    seg = math.hypot(dlat, dlon)
    if seg < 1e-9:
        return lat0, lon0, lat1, lon1
    # Perpendicular to (dlat, dlon) is (-dlon, dlat); shift cable normal
    # to its own direction so parallel pairs render side-by-side.
    off_lat = sign * HEROYA_OFFSET_DEG * (-dlon / seg)
    off_lon = sign * HEROYA_OFFSET_DEG * (dlat / seg)
    return lat0 + off_lat, lon0 + off_lon, lat1 + off_lat, lon1 + off_lon


def write_heroya_snapshot_maps(grid_label: str, results_dir: Path) -> None:
    """Snapshot line-loading maps of the Herøya peninsula at the industry
    peak demand hour and minimum demand hour. One PNG per (scenario, hour)."""
    from matplotlib.patches import FancyArrowPatch

    out_dir = results_dir / "thesis" / "case_studies"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Herøya snapshot maps — {grid_label} grid ===")

    buses_df, lines_df, links_df, bus_latlon = _load_network_static(results_dir)
    kommune_polys = load_kommune_polys()
    snom_series = _load_line_snom(results_dir)
    lat_min, lat_max, lon_min, lon_max = HEROYA_SNAPSHOT_BBOX

    scen_short = {
        '1_base':              'base',
        '2_increased_demand':  'incdem',
        '3_colocated_smr':     'smr',
        '4_large_nuclear':     'ln',
    }

    for scen_key, scen_label in SCENARIOS.items():
        flows = _load_line_flows(results_dir, scen_key)
        if flows is None:
            continue
        for hour_key, snap_dt in HEROYA_SNAPSHOT_HOURS[scen_key].items():
            if snap_dt not in flows.index:
                print(f"  [skip] {scen_key} hour {snap_dt} not in index")
                continue

            fig, ax = plt.subplots(figsize=(10, 7))
            ax.set_facecolor('#F5F5F5')
            mean_lat = (lat_min + lat_max) / 2
            ax.set_aspect(1.0 / math.cos(math.radians(mean_lat)))

            for km in kommune_polys:
                ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                        edgecolor='#BDBDBD', linewidth=0.5, zorder=1)

            for _, row in lines_df.iterrows():
                line_name = row['line']
                bus0, bus1 = row['bus0'], row['bus1']
                if bus0 not in bus_latlon or bus1 not in bus_latlon:
                    continue
                lat0, lon0 = bus_latlon[bus0]
                lat1, lon1 = bus_latlon[bus1]
                snom = row['s_nom']
                v = VOLTAGE_MAP.get(int(snom), 132)
                base_w = VOLTAGE_WIDTHS.get(v, 1.0)
                p0 = flows.loc[snap_dt, line_name] if line_name in flows.columns else 0.0
                loading = abs(p0) / snom if snom > 0 else 0.0
                color, lw, alpha = _loading_style(loading, base_w)
                sign = _heroya_offset_sign(line_name)
                lat0o, lon0o, lat1o, lon1o = _apply_perp_offset(lat0, lon0, lat1, lon1, sign)
                ax.plot([lon0o, lon1o], [lat0o, lat1o], color=color,
                        linewidth=lw, alpha=alpha, zorder=3,
                        solid_capstyle='round')

                if loading >= 0.15 and abs(p0) > 1e-6:
                    if p0 > 0:
                        s_lon, s_lat, e_lon, e_lat = lon0o, lat0o, lon1o, lat1o
                    else:
                        s_lon, s_lat, e_lon, e_lat = lon1o, lat1o, lon0o, lat0o
                    dx, dy = e_lon - s_lon, e_lat - s_lat
                    seg = math.hypot(dx, dy)
                    if seg < 1e-9:
                        continue
                    ux, uy = dx / seg, dy / seg
                    arrow_len = min(0.006, 0.22 * seg)
                    half = 0.5 * arrow_len
                    mid_lon = 0.5 * (s_lon + e_lon)
                    mid_lat = 0.5 * (s_lat + e_lat)
                    arrow = FancyArrowPatch(
                        (mid_lon - ux * half, mid_lat - uy * half),
                        (mid_lon + ux * half, mid_lat + uy * half),
                        arrowstyle='-|>', mutation_scale=10,
                        linewidth=1.0, color='#4A4A4A', alpha=0.8,
                        zorder=8, shrinkA=0, shrinkB=0, clip_on=True)
                    ax.add_patch(arrow)

            for _, row in links_df.iterrows():
                bus0, bus1 = row['bus0'], row['bus1']
                if bus0 in bus_latlon and bus1 in bus_latlon:
                    lat0, lon0 = bus_latlon[bus0]
                    lat1, lon1 = bus_latlon[bus1]
                    ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                            linewidth=0.4, linestyle='--', alpha=0.4, zorder=2)

            major = {'Porsgrunn', 'Herøy', 'Herøya_1', 'Herøya_2', 'Herøya_3',
                     'Herøya_4', 'Knardalstrand', 'Roligheten'}
            labeled = set()
            for bus, (lat, lon) in bus_latlon.items():
                if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
                    continue
                ax.plot(lon, lat, 's', color='#212121', markersize=5,
                        markeredgecolor='white', markeredgewidth=0.4, zorder=5)
                display = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display in major and display not in labeled:
                    labeled.add(display)
                    ax.annotate(display, (lon, lat),
                                fontsize=8, fontweight='bold', color='#212121',
                                textcoords='offset points', xytext=(6, -7),
                                bbox=dict(boxstyle='round,pad=0.2',
                                          facecolor='white', edgecolor='#AAAAAA',
                                          alpha=0.9),
                                zorder=9)

            legend_elements = [
                mlines.Line2D([], [], color='#A5D6A7', lw=1.5, label='< 20%'),
                mlines.Line2D([], [], color='#4CAF50', lw=2.0, label='20–50%'),
                mlines.Line2D([], [], color='#F9A825', lw=2.5, label='50–70%'),
                mlines.Line2D([], [], color='#EF6C00', lw=3.0, label='70–90%'),
                mlines.Line2D([], [], color='#C62828', lw=3.5, label='> 90%'),
                mlines.Line2D([], [], color='#4A4A4A', lw=1.0, marker='>',
                              markersize=5, label='Power flow direction'),
                mlines.Line2D([], [], marker='s', color='w',
                              markerfacecolor='#212121', markersize=5,
                              label='Station'),
            ]
            ax.legend(handles=legend_elements, loc='lower left', fontsize=8,
                      framealpha=0.95, edgecolor='#CCCCCC',
                      title='Line loading', title_fontsize=8.5)

            snap_str = snap_dt.strftime('%Y-%m-%d %H:%M')
            ax.set_title(f'Herøya — Line Loading\n{scen_label} — {snap_str}',
                         fontsize=12, fontweight='bold', pad=10)
            ax.set_xlabel('Longitude', fontsize=9)
            ax.set_ylabel('Latitude', fontsize=9)
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)
            ax.tick_params(labelsize=8)
            fig.tight_layout()

            out_path = out_dir / (
                f"heroya_snapshot_{scen_short[scen_key]}_{hour_key}_{grid_label}.png"
            )
            fig.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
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

    # Lookup line endpoints to support a Grenland-only filter.
    lines_df = pd.read_csv(current_dir / "network_lines.csv")
    endpoints = {row['line']: (row['bus0'], row['bus1'])
                 for _, row in lines_df.iterrows()}
    grenland_set = set(GRENLAND_BUSES)

    def _build_top_table(filter_fn, n=10) -> pd.DataFrame:
        eligible = [(ln, red) for ln, red in avg_reduction.items() if filter_fn(ln)]
        top = sorted(eligible, key=lambda x: x[1], reverse=True)[:n]
        rows = []
        for line, red in top:
            rows.append({
                'Line': line,
                'Current (%)': round(avg_current[line], 1),
                'Future (%)': round(avg_future[line], 1),
                'Reduction (pp)': round(red, 1),
            })
        return pd.DataFrame(rows)

    # Table 1: all of Telemark (top 10 mean-loading reductions).
    table_all = _build_top_table(lambda ln: True)
    _write_table(
        table_all, out_dir, "grid_comparison",
        caption="Lines with largest mean loading reduction from 420 kV upgrade (averaged across scenarios)",
        label="tab:grid_comparison",
    )
    print("\n[All of Telemark]")
    print(table_all.to_string(index=False))
    print(f"  saved → {(out_dir / 'grid_comparison.tex').relative_to(BASE_DIR)}")

    # Table 2: Grenland-touching lines only (at least one endpoint inside the
    # Grenland boundary). Drops Vest-Telemark transit corridors.
    def _grenland_line(ln: str) -> bool:
        b0, b1 = endpoints.get(ln, ('', ''))
        return (b0 in grenland_set) or (b1 in grenland_set)
    table_gr = _build_top_table(_grenland_line)
    _write_table(
        table_gr, out_dir, "grid_comparison_grenland",
        caption="Lines with largest mean loading reduction from 420 kV upgrade, "
                "restricted to lines with at least one endpoint inside the "
                "Grenland boundary (averaged across scenarios)",
        label="tab:grid_comparison_grenland",
    )
    print("\n[Grenland-touching lines only]")
    print(table_gr.to_string(index=False))
    print(f"  saved → {(out_dir / 'grid_comparison_grenland.tex').relative_to(BASE_DIR)}")


# ---------------------------------------------------------------------------
# 4. Import / export
# ---------------------------------------------------------------------------

SCENARIO_COLORS = {
    '1_base':              '#1565C0',
    '2_increased_demand':  '#E65100',
    '3_colocated_smr':     '#2E7D32',
    '4_large_nuclear':     '#7B1FA2',
}


# ---------------------------------------------------------------------------
# Helpers shared by corridor-level congestion analysis.
# ---------------------------------------------------------------------------

def _grenland_line_mask(loading: pd.DataFrame, lines_df: pd.DataFrame) -> list[str]:
    endpoints = {row['line']: (row['bus0'], row['bus1'])
                 for _, row in lines_df.iterrows()}
    grenland_set = set(GRENLAND_BUSES)
    return [ln for ln in loading.columns
            if (endpoints.get(ln, ('', ''))[0] in grenland_set
                or endpoints.get(ln, ('', ''))[1] in grenland_set)]


def _loading_for_area(results_dir: Path, key: str, scope: str,
                      lines_df: pd.DataFrame) -> pd.DataFrame | None:
    loading = _loading_pct(results_dir, key)
    if loading is None:
        return None
    if scope == 'grenland_only':
        cols = _grenland_line_mask(loading, lines_df)
        if not cols:
            return None
        loading = loading[cols]
    return loading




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
    'Herøya_3_300', 'Herøya_3_132', 'Herøy_300', 'Herøy_132',
    'Herøya_1_132', 'Herøya_2_132', 'Herøya_4_132',
    'Knardalstrand_132', 'Roligheten_132',
    'Porsgrunn_132', 'Porsgrunn_300',
    'Grenland_132', 'Grenland_420', 'Rød_132', 'Rød_300', 'Rød_420', 'Gromstul_132',
    'Bamble', 'Bamble_300', 'Brevik', 'Brevik_24kV', 'Langesund', 'Myrene',
    'Porsgrunn_420', 'RØNNINGEN_TRANSFORMATORSTASJON',
]

AREA_BUSES = {
    'Grenland': GRENLAND_BUSES,
}

# Kommuner whose locally-sited hydro/solar should count as Grenland generation
# even when the plant is electrically snapped to a bus outside GRENLAND_BUSES
# (a handful of small Skien/Siljan plants connect to Frogner/Moflata/Opdalen
# etc., which are not in the industrial-area boundary used elsewhere).
GRENLAND_KOMMUNER = {'Porsgrunn', 'Skien', 'Bamble', 'Siljan'}
_GRENLAND_LOCAL_GEN_CACHE: set[str] | None = None


def _grenland_local_generator_names() -> set[str]:
    """Return the set of hydro/solar generator names whose NVE-source kommune
    is one of the four Grenland kommuner, regardless of which bus they ended
    up on after the model's nearest-bus snap."""
    global _GRENLAND_LOCAL_GEN_CACHE
    if _GRENLAND_LOCAL_GEN_CACHE is not None:
        return _GRENLAND_LOCAL_GEN_CACHE
    names: set[str] = set()
    data_dir = BASE_DIR / "data"
    try:
        h = pd.read_csv(data_dir / "Vannkraftverk.csv", encoding='utf-8-sig')
        h = h[h['status'] == 'Drift']
        h = h[h['kommNavn'].isin(GRENLAND_KOMMUNER)]
        names.update('HYDRO_' + h['vannkrv'].astype(str).str.strip())
    except Exception:
        pass
    try:
        s = pd.read_csv(data_dir / "Solkraft_konsesjonsbehandling.csv",
                        encoding='utf-8-sig')
        s = s[s['kommune'].isin(GRENLAND_KOMMUNER)]
        names.update('SOLAR_' + s['anleggNavn'].astype(str).str.strip())
    except Exception:
        pass
    _GRENLAND_LOCAL_GEN_CACHE = names
    return names


def _scenarios_dir_for(results_dir: Path) -> Path:
    if results_dir.name == 'futureGrid':
        return BASE_DIR / "scenarios" / "future"
    return BASE_DIR / "scenarios"


def _load_area_timeseries(
    results_dir: Path,
    scenario_key: str,
    bus_list: list[str],
    extra_gen_names: set[str] | None = None,
) -> pd.DataFrame | None:
    """Return hourly DataFrame for an area: gen_solar, gen_nuclear, gen_hydro,
    demand, net (= gen_total - demand). Indexed by snapshot timestamp.

    `extra_gen_names` is an optional set of hydro/solar generator names to
    include in the local-generation total even if their bus is outside
    ``bus_list`` — used for Grenland to capture plants physically located in
    the four Grenland kommuner but snapped to neighbouring distribution buses.
    """
    scen_dir = _scenarios_dir_for(results_dir) / scenario_key
    if not scen_dir.exists():
        return None

    snapshots = pd.read_csv(scen_dir / "snapshots.csv")
    ts_col = snapshots.columns[0]
    timestamps = pd.to_datetime(snapshots[ts_col])

    # --- generators ---
    gens = pd.read_csv(scen_dir / "generators.csv")
    in_area = gens['bus'].isin(bus_list)
    if extra_gen_names:
        in_area = in_area | gens['name'].isin(extra_gen_names)
    gens_in_area = gens[in_area]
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
    'nuclear': DISPATCH_COLORS['nuclear'],
    'hydro':   DISPATCH_COLORS['hydro'],
    'solar':   DISPATCH_COLORS['solar'],
    'imports': DISPATCH_COLORS['import'],
}
SUPPLY_LABELS = {
    'nuclear': 'Nuclear (local)',
    'hydro':   'Hydro (local)',
    'solar':   'Solar (local)',
    'imports': 'Imports',
}
SUPPLY_ORDER = ['nuclear', 'hydro', 'solar', 'imports']


def _grenland_supply_totals(
    results_dir: Path, buses: list[str],
) -> dict[str, dict[str, float]]:
    """Per-scenario annual GWh totals: local hydro/solar/nuclear + imports."""
    extra = _grenland_local_generator_names()
    out: dict[str, dict[str, float]] = {}
    for key in SCENARIOS:
        df = _load_area_timeseries(results_dir, key, buses, extra_gen_names=extra)
        if df is None:
            continue
        hydro   = df['gen_hydro'].sum()   / 1000
        solar   = df['gen_solar'].sum()   / 1000
        nuclear = df['gen_nuclear'].sum() / 1000
        demand  = df['demand'].sum()      / 1000
        imports = max(0.0, demand - (hydro + solar + nuclear))
        out[key] = {
            'hydro': hydro, 'solar': solar, 'nuclear': nuclear,
            'imports': imports, 'demand': demand,
        }
    return out


def _plot_grenland_supply_pies(
    totals: dict[str, dict[str, float]], out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))

    LABEL_MIN_FRACTION = 0.0  # show labels for every non-zero slice

    for ax, (key, label) in zip(axes, SCENARIOS.items()):
        if key not in totals:
            ax.set_visible(False)
            continue
        t = totals[key]
        present = [k for k in SUPPLY_ORDER if t[k] > 0.5]
        sizes  = [t[k] for k in present]
        colors = [SUPPLY_COLORS[k] for k in present]
        total = sum(sizes)
        labels = [
            f'{t[k]:,.0f} GWh' if (t[k] / total) >= LABEL_MIN_FRACTION else ''
            for k in present
        ]

        wedges, texts = ax.pie(
            sizes, labels=labels, colors=colors,
            startangle=90, labeldistance=1.05,
            textprops={'fontsize': 14},
            wedgeprops={'edgecolor': 'white', 'linewidth': 1.4},
        )
        # Match each label's text colour to its slice colour.
        for text, color in zip(texts, colors):
            text.set_color(color)
        # Stack vertically any labels that landed too close together (e.g.
        # adjacent tiny hydro + solar slices). Push each subsequent
        # overlapping label *away* from the pie centre — down when labels
        # are above the pie, up when they are below.
        prev_pos = None
        for text in texts:
            if not text.get_text():
                continue
            x, y = text.get_position()
            if prev_pos is not None and abs(y - prev_pos[1]) < 0.18:
                offset = -0.18 if prev_pos[1] >= 0 else 0.18
                y = prev_pos[1] + offset
                text.set_position((x, y))
            prev_pos = (x, y)
        ax.set_xlabel(label, fontsize=15, fontweight='bold', labelpad=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=SUPPLY_COLORS[k])
               for k in SUPPLY_ORDER]
    fig.legend(handles, [SUPPLY_LABELS[k] for k in SUPPLY_ORDER],
               loc='upper center', ncol=4, fontsize=14, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.05,
                        wspace=0.35)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def write_area_balance(results_dir: Path) -> None:
    out_dir = results_dir / "thesis" / "area_balance"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Area balance ===")

    summary_rows: list[dict] = []
    for area, buses in AREA_BUSES.items():
        totals = _grenland_supply_totals(results_dir, buses)
        for key, t in totals.items():
            gen_total = t['hydro'] + t['solar'] + t['nuclear']
            summary_rows.append({
                'Scenario':         SCENARIOS[key],
                'Generation (GWh)': round(gen_total, 1),
                'Demand (GWh)':     round(t['demand'], 1),
                'Net (GWh)':        round(gen_total - t['demand'], 1),
            })

        if totals and area == 'Grenland':
            out_path = out_dir / "grenland_supply_pies.png"
            _plot_grenland_supply_pies(totals, out_path)
            print(f"  saved → {out_path.relative_to(BASE_DIR)}")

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
    'Herøya_3_300', 'Herøya_3_132', 'Herøy_300', 'Herøy_132',
    'Herøya_1_132', 'Herøya_2_132', 'Herøya_4_132',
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

def _section_registry() -> dict:
    """Map section name → no-arg callable. Each name is selectable via --only."""
    cur = GRIDS['current']
    fut = GRIDS['future']
    return {
        'energy_balance':           lambda: write_energy_balance(cur),
        'dispatch':                 lambda: write_dispatch_plots(cur),
        'smr_hour_of_day':          lambda: write_smr_hour_of_day(cur),
        'exchange':                 lambda: write_exchange(cur),
        'area_balance':             lambda: write_area_balance(cur),
        'congestion_current':       lambda: write_congestion('current', cur),
        'congestion_future':        lambda: write_congestion('future',  fut),
        'congestion_maps_current':  lambda: write_congestion_maps('current', cur),
        'congestion_maps_future':   lambda: write_congestion_maps('future',  fut),
        'smr_vs_ln_current':        lambda: write_smr_vs_ln_delta('current', cur),
        'smr_vs_ln_future':         lambda: write_smr_vs_ln_delta('future',  fut),
        'nuclear_relief_current':   lambda: write_nuclear_relief_map('current', cur),
        'nuclear_relief_future':    lambda: write_nuclear_relief_map('future',  fut),
        'curtailment_current':      lambda: write_curtailment('current', cur),
        'curtailment_future':       lambda: write_curtailment('future',  fut),
        'gromstul_duration_current':lambda: write_gromstul_duration_curve('current', cur),
        'gromstul_duration_future': lambda: write_gromstul_duration_curve('future',  fut),
        'heroya_duration_current':  lambda: write_heroya_duration_curves('current', cur),
        'heroya_duration_future':   lambda: write_heroya_duration_curves('future',  fut),
        'heroya_snapshot_current':  lambda: write_heroya_snapshot_maps('current', cur),
        'heroya_snapshot_future':   lambda: write_heroya_snapshot_maps('future',  fut),
        'bamble_duration_current':  lambda: write_bamble_duration_curves('current', cur),
        'bamble_duration_future':   lambda: write_bamble_duration_curves('future',  fut),
        'bamble_snapshot_current':  lambda: write_bamble_snapshot_maps('current', cur),
        'bamble_snapshot_future':   lambda: write_bamble_snapshot_maps('future',  fut),
        'grid_comparison':          lambda: write_grid_comparison(cur, fut),
        'corridor_highlight_current': lambda: write_corridor_highlight_map('current', cur),
        'corridor_highlight_future':  lambda: write_corridor_highlight_map('future',  fut),
        'corridor_ldc_current':       lambda: write_corridor_ldc('current', cur),
        'corridor_ldc_future':        lambda: write_corridor_ldc('future',  fut),
    }


def main() -> None:
    """Run all sections by default. Use --only to run a subset, --list to
    discover section names.

    Grid-invariant outputs (energy balance, dispatch, exchange, area balance)
    are generated once from the current-grid results — future-grid dispatch
    and energy balances are identical within rounding."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', metavar='SECTION',
                        help='Run only these section(s). Use --list for names.')
    parser.add_argument('--list', action='store_true',
                        help='List available section names and exit.')
    args = parser.parse_args()

    sections = _section_registry()

    if args.list:
        for name in sections:
            print(name)
        return

    if args.only:
        for name in args.only:
            if name not in sections:
                print(f"[skip] unknown section: {name} "
                      f"(use --list to see options)")
                continue
            sections[name]()
        return

    # Default: run everything (preserving original main flow).
    for name in sections:
        sections[name]()


if __name__ == "__main__":
    main()
