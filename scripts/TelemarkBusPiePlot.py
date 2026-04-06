# -*- coding: utf-8 -*-
"""
Telemark Power Grid — Bus Pie Chart Network Visualization
==========================================================
Creates a PyPSA-USA style network map where each bus displays a pie chart
showing the composition of demand (industry/business/households) and
generation (hydro/solar/nuclear) at that bus for a given snapshot hour.

Usage:
    # After running TelemarkAnalysis.py (network-based):
    plot_bus_pie_map(network, snapshot_idx=0)

    # From exported CSVs only (no PyPSA needed):
    plot_bus_pie_map_from_csv('3_colocated_smr', snapshot_idx=peak_idx)

Author: Daniel James Whiting
Date: 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.patches import FancyArrowPatch
import math
import re
import csv
import struct
import os
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model" / "data"
BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
RESULTS_DIR = BASE_DIR / "results"
SCENARIOS_DIR = BASE_DIR / "scenarios"

KOMMUNE_CSV = DATA_DIR / "Kommunegrense_N250.csv"
KOMMUNE_SHP = DATA_DIR / "Kommunegrense_N250.shp"

# --- Color scheme ---
# Demand: warm colors
COLOR_INDUSTRY   = '#D84315'   # Deep burnt orange
COLOR_DATACENTER = '#AD1457'   # Magenta-pink
COLOR_BUSINESS   = '#F9A825'   # Bright gold
COLOR_HOUSEHOLDS = '#EF5350'   # Soft red

# Generation: cool colors
COLOR_HYDRO    = '#1565C0'     # Blue
COLOR_SOLAR    = '#76FF03'     # Neon green (distinct from gold)
COLOR_NUCLEAR  = '#7B1FA2'     # Purple
COLOR_EXTERNAL = '#90A4AE'     # Blue-grey

# Lines
VOLTAGE_COLORS = {
    420: '#D32F2F', 300: '#E65100', 145: '#7B1FA2',
    132: '#1565C0', 66: '#2E7D32',
}
VOLTAGE_WIDTHS = {420: 2.0, 300: 1.6, 145: 1.2, 132: 0.9, 66: 0.6}

CATEGORY_COLORS = {
    'households': COLOR_HOUSEHOLDS, 'industry': COLOR_INDUSTRY,
    'business': COLOR_BUSINESS, 'datacenter': COLOR_DATACENTER,
    'other': '#BDBDBD',
    'hydro': COLOR_HYDRO, 'solar': COLOR_SOLAR,
    'nuclear': COLOR_NUCLEAR, 'external': COLOR_EXTERNAL,
}

# ============================================================================
# HELPERS
# ============================================================================

def utm33_to_latlon(x, y):
    a = 6378137.0; f = 1/298.257223563; k0 = 0.9996
    e = math.sqrt(2*f - f*f); e2 = e*e/(1-e*e); lon0 = math.radians(15)
    M = y / k0; mu = M / (a * (1 - e*e/4 - 3*e**4/64 - 5*e**6/256))
    e1 = (1 - math.sqrt(1 - e*e)) / (1 + math.sqrt(1 - e*e))
    p1 = (mu + (3*e1/2 - 27*e1**3/32)*math.sin(2*mu)
           + (21*e1**2/16 - 55*e1**4/32)*math.sin(4*mu)
           + (151*e1**3/96)*math.sin(6*mu))
    N1 = a / math.sqrt(1 - e*e*math.sin(p1)**2)
    T1 = math.tan(p1)**2; C1 = e2 * math.cos(p1)**2
    R1 = a*(1-e*e) / (1 - e*e*math.sin(p1)**2)**1.5
    D = (x - 500000) / (N1*k0)
    lat = p1 - (N1*math.tan(p1)/R1) * (
        D*D/2 - (5+3*T1+10*C1-4*C1*C1-9*e2)*D**4/24
        + (61+90*T1+298*C1+45*T1*T1-252*e2-3*C1*C1)*D**6/720)
    lon = lon0 + (D - (1+2*T1+C1)*D**3/6
        + (5-2*C1+28*T1-3*C1*C1+8*e2+24*T1*T1)*D**5/120) / math.cos(p1)
    return math.degrees(lat), math.degrees(lon)


def read_shp(filepath):
    records = []
    with open(filepath, 'rb') as f:
        f.seek(24); file_length = struct.unpack('>i', f.read(4))[0] * 2; f.seek(100)
        while f.tell() < file_length:
            struct.unpack('>i', f.read(4))
            cl = struct.unpack('>i', f.read(4))[0] * 2; sp = f.tell()
            st = struct.unpack('<i', f.read(4))[0]
            if st == 0: records.append(None)
            elif st == 1:
                x, y = struct.unpack('<2d', f.read(16))
                records.append({'type': 'Point', 'x': x, 'y': y})
            elif st in (3, 5):
                struct.unpack('<4d', f.read(32))
                np2 = struct.unpack('<i', f.read(4))[0]
                npt = struct.unpack('<i', f.read(4))[0]
                struct.unpack(f'<{np2}i', f.read(4*np2))
                pts = [struct.unpack('<2d', f.read(16)) for _ in range(npt)]
                records.append({'type': 'Polyline' if st == 3 else 'Polygon', 'points': pts})
            else: records.append(None)
            f.seek(sp + cl)
    return records


def get_bus_latlon(network):
    bus_latlon = {}
    for bus in network.buses.index:
        x, y = network.buses.loc[bus, 'x'], network.buses.loc[bus, 'y']
        if x != 0 and y != 0:
            lat, lon = utm33_to_latlon(x, y)
            bus_latlon[bus] = (lat, lon)
    return bus_latlon


def get_line_voltage(s_nom):
    return {1500: 420, 1000: 300, 300: 145, 280: 132, 100: 66}.get(int(s_nom), 132)


def load_kommune_boundaries():
    rows = []
    with open(KOMMUNE_CSV, 'r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rows.append({'name': r.get('kommune', '').strip(),
                         'fylke_nr': r.get('fyNr', '').strip()})
    geoms = read_shp(KOMMUNE_SHP)
    polys = []
    for i, a in enumerate(rows):
        if a['fylke_nr'] == '40' and i < len(geoms) and geoms[i]:
            lls = [utm33_to_latlon(p[0], p[1]) for p in geoms[i]['points']]
            polys.append({'name': a['name'],
                          'lats': [l[0] for l in lls],
                          'lons': [l[1] for l in lls]})
    return polys


def classify_load(name):
    n = name.lower()
    if 'datacenter' in n: return 'datacenter'
    elif 'industry' in n: return 'industry'
    elif 'business' in n: return 'business'
    elif 'household' in n: return 'households'
    return 'other'


def classify_generator(name, carrier):
    if carrier == 'hydro': return 'hydro'
    elif carrier == 'solar': return 'solar'
    elif carrier == 'nuclear': return 'nuclear'
    elif carrier == 'external_grid': return 'skip'
    return 'skip'


# ============================================================================
# DATA AGGREGATION
# ============================================================================

def aggregate_bus_data(network, snapshot_idx=0):
    snapshot = network.snapshots[snapshot_idx]
    bus_data = {bus: {'demand': {}, 'generation': {}} for bus in network.buses.index}

    for load_name in network.loads.index:
        bus = network.loads.loc[load_name, 'bus']
        cat = classify_load(load_name)
        if not network.loads_t.p_set.empty and load_name in network.loads_t.p_set.columns:
            mw = network.loads_t.p_set.loc[snapshot, load_name]
        else:
            mw = network.loads.loc[load_name, 'p_set']
        if mw > 0.1 and bus in bus_data:
            bus_data[bus]['demand'][cat] = bus_data[bus]['demand'].get(cat, 0) + mw

    for gen_name in network.generators.index:
        bus = network.generators.loc[gen_name, 'bus']
        carrier = network.generators.loc[gen_name, 'carrier']
        cat = classify_generator(gen_name, carrier)
        if cat == 'skip': continue
        if not network.generators_t.p.empty and gen_name in network.generators_t.p.columns:
            mw = network.generators_t.p.loc[snapshot, gen_name]
        else:
            mw = 0
        if mw > 0.1 and bus in bus_data:
            bus_data[bus]['generation'][cat] = bus_data[bus]['generation'].get(cat, 0) + mw

    return bus_data


# ============================================================================
# CIRCULAR PIE DRAWING (in display coordinates)
# ============================================================================

def draw_pie_at_point(ax, lon, lat, sizes, colors, radius_px):
    """Draw a perfectly circular pie chart at (lon, lat)."""
    if not sizes or sum(sizes) == 0:
        return

    total = sum(sizes)
    start_angle = 90

    for size, color in zip(sizes, colors):
        if size <= 0: continue
        angle = 360 * size / total
        theta1 = start_angle - angle
        theta2 = start_angle

        wedge = mpatches.Wedge(
            (lon, lat), radius_px, theta1, theta2,
            facecolor=color, edgecolor='white', linewidth=0.4,
            transform=ax.transData, zorder=10,
        )
        ax.add_patch(wedge)
        start_angle -= angle


# ============================================================================
# FLOW ARROWS — data-based (used by the core drawing routine)
# ============================================================================

def _draw_flow_arrows_from_data(ax, lines_df, bus_latlon, line_flows_snapshot,
                                  line_loading, min_loading_for_arrow=0.15,
                                  major_only=False):
    """Draw directional flow arrows from pre-built data structures."""
    for _, row in lines_df.iterrows():
        line_name = row['line']
        bus0, bus1 = row['bus0'], row['bus1']
        s_nom = row['s_nom']
        v = get_line_voltage(s_nom)

        if major_only and v < 300:
            continue
        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue

        p0 = line_flows_snapshot.get(line_name, 0.0)
        loading = line_loading.get(line_name, 0.0)

        if abs(p0) < 1e-6 or loading < min_loading_for_arrow:
            continue

        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]

        if p0 > 0:
            s_lon, s_lat, e_lon, e_lat = lon0, lat0, lon1, lat1
        else:
            s_lon, s_lat, e_lon, e_lat = lon1, lat1, lon0, lat0

        dx, dy = e_lon - s_lon, e_lat - s_lat
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-9:
            continue

        ux, uy = dx / seg_len, dy / seg_len
        arrow_len = min(0.028, 0.22 * seg_len)
        half_len = 0.5 * arrow_len
        mid_lon = 0.5 * (s_lon + e_lon)
        mid_lat = 0.5 * (s_lat + e_lat)

        arrow = FancyArrowPatch(
            (mid_lon - ux * half_len, mid_lat - uy * half_len),
            (mid_lon + ux * half_len, mid_lat + uy * half_len),
            arrowstyle='-|>',
            mutation_scale=14,
            linewidth=1.4,
            color='#4A4A4A',
            alpha=0.85,
            zorder=8,
            shrinkA=0,
            shrinkB=0
        )
        ax.add_patch(arrow)


# ============================================================================
# CORE DRAWING ROUTINE (shared by network-based and CSV-based variants)
# ============================================================================

def _draw_pie_map_core(ax, bus_latlon, bus_data, lines_df, links_df,
                        line_loading, line_flows_snapshot, kommune_polys,
                        scenario_name, snapshot_str,
                        min_pie_radius, max_pie_radius,
                        show_line_loading, xlim, ylim, major_only_arrows):
    """
    Draw the full bus pie map onto ax.

    Parameters
    ----------
    lines_df  : DataFrame with columns ['line', 'bus0', 'bus1', 's_nom']
    links_df  : DataFrame with columns ['bus0', 'bus1']
    line_loading       : dict {line_name: loading_fraction}
    line_flows_snapshot: dict {line_name: p0_mw}
    """
    ax.set_facecolor('#F5F5F5')

    mean_lat = np.mean([lat for lat, lon in bus_latlon.values()])
    lon_correction = np.cos(np.deg2rad(mean_lat))
    if lon_correction <= 0 or np.isnan(lon_correction):
        lon_correction = np.cos(np.deg2rad(59.5))
    ax.set_aspect(1.0 / lon_correction)

    # Bus totals for pie sizing
    bus_totals = {}
    for bus, data in bus_data.items():
        t = max(sum(data['demand'].values()), sum(data['generation'].values()))
        if t > 0.5:
            bus_totals[bus] = t

    if not bus_totals:
        print("    No active buses!")
        return

    max_total = max(bus_totals.values())

    def scale_radius(total):
        frac = math.sqrt(total / max_total)
        return min_pie_radius + frac * (max_pie_radius - min_pie_radius)

    # Kommune boundaries
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                edgecolor='#BDBDBD', linewidth=0.5, zorder=1)

    # Lines colored by loading
    for _, row in lines_df.iterrows():
        line_name = row['line']
        bus0, bus1 = row['bus0'], row['bus1']
        s_nom = row['s_nom']

        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue

        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]
        v = get_line_voltage(s_nom)
        loading = line_loading.get(line_name, 0)

        if show_line_loading and loading > 0:
            if loading >= 0.9:
                lcolor, lwidth, lalpha = '#C62828', VOLTAGE_WIDTHS.get(v, 0.8) * 2.0, 0.85
            elif loading >= 0.7:
                lcolor, lwidth, lalpha = '#EF6C00', VOLTAGE_WIDTHS.get(v, 0.8) * 1.5, 0.7
            elif loading >= 0.5:
                lcolor, lwidth, lalpha = '#F9A825', VOLTAGE_WIDTHS.get(v, 0.8) * 1.2, 0.6
            else:
                lcolor, lwidth, lalpha = '#4CAF50', VOLTAGE_WIDTHS.get(v, 0.8), 0.4
        else:
            lcolor = VOLTAGE_COLORS.get(v, '#BDBDBD')
            lwidth = VOLTAGE_WIDTHS.get(v, 0.8)
            lalpha = 0.35

        ax.plot([lon0, lon1], [lat0, lat1], color=lcolor,
                linewidth=lwidth, alpha=lalpha, zorder=2,
                solid_capstyle='round')

    # Transformer links (dashed, faint)
    for _, row in links_df.iterrows():
        bus0, bus1 = row['bus0'], row['bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                    linewidth=0.4, linestyle='--', alpha=0.25, zorder=2)

    # Flow arrows
    _draw_flow_arrows_from_data(
        ax, lines_df, bus_latlon, line_flows_snapshot, line_loading,
        min_loading_for_arrow=0.15, major_only=major_only_arrows
    )

    # Pie charts (largest first so small ones render on top)
    sorted_buses = sorted(bus_totals.items(), key=lambda x: -x[1])
    for bus, total in sorted_buses:
        if bus not in bus_latlon:
            continue
        lat, lon = bus_latlon[bus]
        data = bus_data[bus]
        r_lat = scale_radius(total)
        r_lon = r_lat / lon_correction

        sizes, colors = [], []
        for cat in ['industry', 'datacenter', 'business', 'households', 'other']:
            val = data['demand'].get(cat, 0)
            if val > 0.1:
                sizes.append(val)
                colors.append(CATEGORY_COLORS[cat])
        for cat in ['hydro', 'nuclear', 'solar', 'external']:
            val = data['generation'].get(cat, 0)
            if val > 0.1:
                sizes.append(val)
                colors.append(CATEGORY_COLORS[cat])

        if not sizes:
            continue

        total_val = sum(sizes)
        start_angle = 90
        for size, color in zip(sizes, colors):
            if size <= 0:
                continue
            angle = 360 * size / total_val
            theta1 = start_angle - angle
            theta2 = start_angle
            n_pts = max(4, int(angle / 3))
            angles_rad = np.linspace(math.radians(theta1), math.radians(theta2), n_pts)
            xs = [lon] + [lon + r_lon * math.cos(a) for a in angles_rad] + [lon]
            ys = [lat] + [lat + r_lat * math.sin(a) for a in angles_rad] + [lat]
            ax.fill(xs, ys, facecolor=color, edgecolor='white',
                    linewidth=0.4, zorder=10)
            start_angle -= angle

    # Labels for major buses
    major_buses = [
        'Rød_132', 'Gromstul_132', 'Porsgrunn_132', 'Grenland_420', 'Herøya_3_300',
        'Herøya_1_132', 'Herøya_2a_132', 'Herøya_2b_132', 'Knardalstrand_132',
        'Bamble', 'Brevik', 'Tokke', 'Vinje', 'Songa',
        'Rjukan_132', 'Vemorktoppen_300', 'TINNESGATA', 'Flatin',
        'Sørtveit_420', 'Hovholt_132', 'Einangsmoen',
    ]
    labeled = set()
    for bus in major_buses:
        if bus in bus_latlon and bus in bus_totals:
            lat, lon = bus_latlon[bus]
            display = re.sub(r'_(420|300|145|132|66)$', '', bus)
            if display not in labeled:
                labeled.add(display)
                r = scale_radius(bus_totals[bus]) / lon_correction
                ax.annotate(
                    display, (lon + r + 0.03, lat),
                    fontsize=6.5, fontweight='bold', color='#333333',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.8),
                    zorder=15)

    # Legend
    legend_demand = [
        mpatches.Patch(fc=COLOR_INDUSTRY,   ec='white', label='Industry'),
        mpatches.Patch(fc=COLOR_DATACENTER, ec='white', label='Datacenter'),
        mpatches.Patch(fc=COLOR_BUSINESS,   ec='white', label='Business'),
        mpatches.Patch(fc=COLOR_HOUSEHOLDS, ec='white', label='Households'),
    ]
    legend_gen = [
        mpatches.Patch(fc=COLOR_HYDRO,    ec='white', label='Hydro'),
        mpatches.Patch(fc=COLOR_NUCLEAR,  ec='white', label='Nuclear'),
        mpatches.Patch(fc=COLOR_SOLAR,    ec='white', label='Solar'),
    ]
    legend_lines = [
        mlines.Line2D([], [], color='#4CAF50', lw=1.5, label='<50% loaded'),
        mlines.Line2D([], [], color='#F9A825', lw=2.0, label='50-70%'),
        mlines.Line2D([], [], color='#EF6C00', lw=2.5, label='70-90%'),
        mlines.Line2D([], [], color='#C62828', lw=3.0, label='>90%'),
    ]
    all_handles = (legend_demand + legend_gen
                   + [mlines.Line2D([], [], color='none', label='')]
                   + legend_lines)
    ax.legend(handles=all_handles, loc='lower left', fontsize=7,
              framealpha=0.95, edgecolor='#CCCCCC',
              title='  Demand              Generation          Line loading',
              title_fontsize=7.5, ncol=3, columnspacing=1.2,
              handlelength=1.2, handleheight=1.0)

    # Title
    title = 'Telemark Power Grid — Bus Dispatch Snapshot'
    if scenario_name:
        title += f'\n{scenario_name} — Hour: {snapshot_str}'
    else:
        title += f'\nHour: {snapshot_str}'
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.tick_params(labelsize=8)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)


# ============================================================================
# MAIN PLOT — network-based (original interface, unchanged)
# ============================================================================

def plot_bus_pie_map(network, snapshot_idx=0, scenario_name='',
                     output_path=None, figsize=(16, 18),
                     min_pie_radius=0.012, max_pie_radius=0.065,
                     show_line_loading=True,
                     xlim=None, ylim=None,
                     major_only_arrows=False):
    """
    Plot network map with circular bus pie charts and line loading.
    Requires a solved PyPSA network object.
    """
    snapshot = network.snapshots[snapshot_idx]
    snapshot_str = str(snapshot)[:16]
    print(f"\n  Plotting bus pie map — snapshot {snapshot_idx}: {snapshot}")

    bus_latlon = get_bus_latlon(network)
    bus_data = aggregate_bus_data(network, snapshot_idx)

    # Line loading and per-line flows at this snapshot
    line_loading = {}
    line_flows_snapshot = {}
    if show_line_loading and not network.lines_t.p0.empty:
        for line_name in network.lines.index:
            if line_name in network.lines_t.p0.columns:
                p0 = network.lines_t.p0.loc[snapshot, line_name]
                s_nom = network.lines.loc[line_name, 's_nom']
                line_loading[line_name] = abs(p0) / s_nom if s_nom > 0 else 0
                line_flows_snapshot[line_name] = p0

    # Build DataFrames from network (same shape as the CSV-exported versions)
    lines_df = network.lines[['bus0', 'bus1', 's_nom']].copy()
    lines_df.index.name = 'line'
    lines_df = lines_df.reset_index()

    links_df = network.links[['bus0', 'bus1']].copy()
    links_df.index.name = 'link'
    links_df = links_df.reset_index()

    kommune_polys = load_kommune_boundaries()
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    _draw_pie_map_core(
        ax, bus_latlon, bus_data, lines_df, links_df,
        line_loading, line_flows_snapshot, kommune_polys,
        scenario_name, snapshot_str,
        min_pie_radius, max_pie_radius,
        show_line_loading, xlim, ylim, major_only_arrows
    )

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"    Saved: {output_path}")
    plt.show()
    return fig, ax


# ============================================================================
# MAIN PLOT — CSV-based (no PyPSA needed)
# ============================================================================

def plot_bus_pie_map_from_csv(scenario_name, snapshot_idx=0,
                               scenario_name_label='',
                               output_path=None, figsize=(16, 18),
                               min_pie_radius=0.012, max_pie_radius=0.065,
                               show_line_loading=True,
                               xlim=None, ylim=None,
                               major_only_arrows=False):
    """
    Plot bus pie map loading all data from exported CSVs.
    No PyPSA network object required — can be called from TelemarkResultsPlotting.py.

    Parameters
    ----------
    scenario_name       : str  e.g. '2_increased_demand'
    snapshot_idx        : int  row index (0-based) — same as used in hourly_*.csv
    scenario_name_label : str  human-readable label for the plot title
    """
    # --- Load network topology ---
    buses_df  = pd.read_csv(RESULTS_DIR / 'network_buses.csv')
    lines_df  = pd.read_csv(RESULTS_DIR / 'network_lines.csv')
    links_df  = pd.read_csv(RESULTS_DIR / 'network_links.csv')

    # --- Load OPF results ---
    gen_p = pd.read_csv(RESULTS_DIR / f'generators-p_{scenario_name}.csv',
                        index_col=0, parse_dates=True)
    line_flows = pd.read_csv(RESULTS_DIR / f'line_flows_{scenario_name}.csv',
                             index_col=0, parse_dates=True)

    # --- Load scenario metadata ---
    scenario_dir = SCENARIOS_DIR / scenario_name
    generators_meta = pd.read_csv(scenario_dir / 'generators.csv', index_col=0)
    loads_meta      = pd.read_csv(scenario_dir / 'loads.csv',      index_col=0)
    loads_p_set     = pd.read_csv(scenario_dir / 'loads-p_set.csv',
                                  index_col=0, parse_dates=True)

    # --- Resolve snapshot timestamp ---
    snapshot = gen_p.index[snapshot_idx]
    snapshot_str = str(snapshot)[:16]
    label = scenario_name_label or scenario_name
    print(f"\n  Plotting bus pie map (CSV) — {label} — {snapshot_str}")

    # --- Build bus lat/lon ---
    bus_latlon = {}
    for _, row in buses_df.iterrows():
        if row['x_utm'] != 0 and row['y_utm'] != 0:
            lat, lon = utm33_to_latlon(row['x_utm'], row['y_utm'])
            bus_latlon[row['bus']] = (lat, lon)

    # --- Aggregate bus demand and generation ---
    all_buses = set(buses_df['bus'])
    bus_data = {bus: {'demand': {}, 'generation': {}} for bus in all_buses}

    for load_name in loads_meta.index:
        bus = loads_meta.loc[load_name, 'bus']
        cat = classify_load(load_name)
        if load_name in loads_p_set.columns and snapshot in loads_p_set.index:
            mw = loads_p_set.loc[snapshot, load_name]
        elif 'p_set' in loads_meta.columns:
            mw = loads_meta.loc[load_name, 'p_set']
        else:
            mw = 0
        if mw > 0.1 and bus in bus_data:
            bus_data[bus]['demand'][cat] = bus_data[bus]['demand'].get(cat, 0) + mw

    for gen_name in generators_meta.index:
        if gen_name.startswith('SHED_'):
            continue
        bus = generators_meta.loc[gen_name, 'bus']
        carrier = generators_meta.loc[gen_name, 'carrier']
        cat = classify_generator(gen_name, carrier)
        if cat == 'skip':
            continue
        if gen_name in gen_p.columns and snapshot in gen_p.index:
            mw = gen_p.loc[snapshot, gen_name]
        else:
            mw = 0
        if mw > 0.1 and bus in bus_data:
            bus_data[bus]['generation'][cat] = bus_data[bus]['generation'].get(cat, 0) + mw

    # --- Line loading and flows at this snapshot ---
    line_loading = {}
    line_flows_snapshot = {}
    if show_line_loading and snapshot in line_flows.index:
        for _, row in lines_df.iterrows():
            line_name = row['line']
            s_nom = row['s_nom']
            if line_name in line_flows.columns:
                p0 = line_flows.loc[snapshot, line_name]
                line_flows_snapshot[line_name] = p0
                line_loading[line_name] = abs(p0) / s_nom if s_nom > 0 else 0

    kommune_polys = load_kommune_boundaries()
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    _draw_pie_map_core(
        ax, bus_latlon, bus_data, lines_df, links_df,
        line_loading, line_flows_snapshot, kommune_polys,
        label, snapshot_str,
        min_pie_radius, max_pie_radius,
        show_line_loading, xlim, ylim, major_only_arrows
    )

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"    Saved: {output_path}")
    plt.show()
    return fig, ax
