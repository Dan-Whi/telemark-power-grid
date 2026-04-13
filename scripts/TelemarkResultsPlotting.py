# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Results Plotting
======================================

Input:  results/hourly_*.csv
Output: results/plots/

Author: Daniel James Whiting
Date: 2026
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import math
import struct
import csv
import re
from matplotlib.patches import FancyArrowPatch

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
RESULTS_DIR = BASE_DIR / "results"

DATA_DIR = BASE_DIR / "data"
KOMMUNE_CSV_PATH = DATA_DIR / "Kommunegrense_N250.csv"
KOMMUNE_SHP_PATH = DATA_DIR / "Kommunegrense_N250.shp"
 
VOLTAGE_MAP = {1500: 420, 1000: 300, 300: 145, 280: 132, 100: 66}
VOLTAGE_WIDTHS = {420: 2.5, 300: 2.0, 145: 1.5, 132: 1.2, 66: 0.8}
 

SCENARIO_NAMES = {
    '1_base': 'Base case',
    '2_increased_demand': 'Increased demand',
    '3_colocated_smr': 'Co-located SMRs',
    '4_large_nuclear': 'Large nuclear',
}

SCENARIO_COLORS = {
    '1_base': '#1565C0',
    '2_increased_demand': '#E65100',
    '3_colocated_smr': '#2E7D32',
    '4_large_nuclear': '#7B1FA2',
}

SCENARIO_LABELS = {
    '1_base': 'Base case',
    '2_increased_demand': 'Increased demand',
    '3_colocated_smr': 'Co-located SMRs',
    '4_large_nuclear': 'Large nuclear',
}

GRENLAND_BUSES = [
    'Herøya_3_300', 'Herøy_300', 'Herøya_1_132', 'Herøya_2a_132', 'Herøya_2b_132',
    'Knardalstrand_132', 'Roligheten_132',
    'Porsgrunn_132', 'Porsgrunn_300',
    'Grenland_132', 'Grenland_420', 'Rød_132', 'Rød_300', 'Rød_420', 'Gromstul_132',
    'Bamble', 'Brevik', 'Brevik_24kV', 'Langesund', 'Myrene',
    'RØNNINGEN_TRANSFORMATORSTASJON',
]

PLOT_SCENARIOS = [
    '2_increased_demand',
    '3_colocated_smr',
    '4_large_nuclear',
]

SOURCE_COLORS = {
    'Local hydro': '#1565C0',
    'Local solar': '#FFC107',
    'Local nuclear': '#7B1FA2',
    'Supply from outside Grenland': '#E65100',
}

def load_hourly_results():
    """Load exported hourly CSVs into a dict of DataFrames."""
    results = {}

    for scenario_name in SCENARIO_NAMES:
        filepath = RESULTS_DIR / f"hourly_{scenario_name}.csv"
        if filepath.exists():
            df = pd.read_csv(filepath, parse_dates=['timestamp'])
            results[scenario_name] = df
            print(f"Loaded {filepath.name}: {len(df)} rows")
        else:
            print(f"WARNING: Missing {filepath.name}")

    return results


# --------------------------------------------------------------------------
# PLOTTING
# --------------------------------------------------------------------------

def plot_dispatch_comparison(results_dict, output_dir):
    """Stacked bar chart of annual generation mix per scenario."""
    fig, ax = plt.subplots(figsize=(10, 6))

    scenarios = list(results_dict.keys())
    labels = [SCENARIO_LABELS.get(s, s) for s in scenarios]
    x = np.arange(len(scenarios))
    width = 0.6

    hydro = [results_dict[s]['hydro_mw'].sum() / 1000 for s in scenarios]
    nuclear = [results_dict[s]['nuclear_mw'].sum() / 1000 for s in scenarios]
    solar = [results_dict[s]['solar_mw'].sum() / 1000 for s in scenarios]
    imp = [results_dict[s]['import_mw'].sum() / 1000 for s in scenarios]
    shed = [results_dict[s]['load_shedding_mw'].sum() / 1000 for s in scenarios]

    bars_hydro = ax.bar(x, hydro, width, label='Hydro', color='#1565C0')
    bars_nuclear = ax.bar(x, nuclear, width, bottom=hydro, label='Nuclear', color='#7B1FA2')
    bottom2 = [h + n for h, n in zip(hydro, nuclear)]
    bars_solar = ax.bar(x, solar, width, bottom=bottom2, label='Solar', color='#FFC107')
    bottom3 = [b + s for b, s in zip(bottom2, solar)]
    bars_import = ax.bar(x, imp, width, bottom=bottom3, label='Import', color='#E65100')
    bottom4 = [b + i for b, i in zip(bottom3, imp)]
    if max(shed) > 0:
        ax.bar(x, shed, width, bottom=bottom4, label='Load shedding', color='#D32F2F')

    # Demand line
    demand = [results_dict[s]['total_demand_mw'].sum() / 1000 for s in scenarios]
    ax.plot(x, demand, 'ko--', markersize=8, linewidth=2, label='Demand', zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Annual energy (GWh)', fontsize=11)
    ax.set_title('Annual generation mix by scenario', fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'dispatch_comparison.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: dispatch_comparison.png")
    plt.show()


def plot_import_export_bars(results_dict, output_dir):
    """Simple import/export bar chart per scenario."""
    fig, ax = plt.subplots(figsize=(10, 5))

    scenarios = list(results_dict.keys())
    labels = [SCENARIO_LABELS.get(s, s) for s in scenarios]
    x = np.arange(len(scenarios))
    width = 0.35

    imp = [results_dict[s]['import_mw'].sum() / 1000 for s in scenarios]
    exp = [results_dict[s]['export_mw'].sum() / 1000 for s in scenarios]

    ax.bar(x - width/2, imp, width, label='Import', color='#E65100', alpha=0.85)
    ax.bar(x + width/2, exp, width, label='Export', color='#1565C0', alpha=0.85)

    # Add value labels
    for i in range(len(scenarios)):
        if imp[i] > 0:
            ax.text(i - width/2, imp[i] + 100, f'{imp[i]:.0f}',
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
        if exp[i] > 0:
            ax.text(i + width/2, exp[i] + 100, f'{exp[i]:.0f}',
                    ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Annual energy (GWh)', fontsize=11)
    ax.set_title('Grid import and export by scenario', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'import_export_comparison.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: import_export_comparison.png")
    plt.show()


def plot_import_hours(results_dict, output_dir):
    """Monthly count of import hours for each scenario (grouped bar chart)."""
    scenarios = list(results_dict.keys())
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    n_scenarios = len(scenarios)
    x = np.arange(12)
    bar_width = 0.8 / n_scenarios

    fig, ax = plt.subplots(figsize=(12, 5))

    for i, scenario in enumerate(scenarios):
        df = results_dict[scenario].copy()
        df['month'] = df['timestamp'].dt.month
        monthly_hours = df[df['import_mw'] > 0].groupby('month').size().reindex(
            range(1, 13), fill_value=0)
        offset = (i - n_scenarios / 2 + 0.5) * bar_width
        ax.bar(x + offset, monthly_hours.values, width=bar_width,
               color=SCENARIO_COLORS[scenario], label=SCENARIO_LABELS[scenario],
               alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(month_labels)
    ax.set_ylabel('Hours with import')
    ax.set_xlabel('Month')
    ax.set_title('Monthly import hours by scenario')
    ax.legend(loc='upper right', fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    # Annotate total import hours per scenario in legend area
    totals = {s: int((results_dict[s]['import_mw'] > 0).sum()) for s in scenarios}
    note = '  |  '.join(f"{SCENARIO_LABELS[s]}: {totals[s]} h" for s in scenarios)
    fig.text(0.5, -0.02, f"Annual import hours — {note}",
             ha='center', fontsize=8, color='#555555')

    plt.tight_layout()
    out = Path(output_dir) / "plots" / "import_hours.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {out}")
    plt.show()


def plot_net_import_duration(results_dict, output_dir):
    """Duration curve of net import (sorted hourly values) for all scenarios."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for scenario_name, df in results_dict.items():
        net_import = df['import_mw'] - df['export_mw']
        sorted_vals = net_import.sort_values(ascending=False).values
        hours = np.arange(1, len(sorted_vals) + 1)
        color = SCENARIO_COLORS.get(scenario_name, '#333333')
        label = SCENARIO_LABELS.get(scenario_name, scenario_name)
        ax.plot(hours, sorted_vals, color=color, linewidth=1.5,
                label=label, alpha=0.85)

    ax.axhline(y=0, color='black', linewidth=0.5, linestyle='-')
    ax.fill_between([0, 8784], 0, ax.get_ylim()[1], alpha=0.05, color='red')
    ax.fill_between([0, 8784], ax.get_ylim()[0], 0, alpha=0.05, color='blue')

    ax.set_xlabel('Hours (sorted)', fontsize=11)
    ax.set_ylabel('Net import (MW)\n(positive = import, negative = export)', fontsize=10)
    ax.set_title('Net import duration curve', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 8784)
    ax.legend(fontsize=9, loc='upper right', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'net_import_duration.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: net_import_duration.png")
    plt.show()


def plot_monthly_energy_balance(results_dict, output_dir):
    """Monthly stacked energy balance for each scenario (2x2 grid)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()

    for idx, (scenario_name, df) in enumerate(results_dict.items()):
        ax = axes[idx]
        df_monthly = df.copy()
        df_monthly['month'] = pd.to_datetime(df_monthly['timestamp']).dt.month

        monthly = df_monthly.groupby('month').agg({
            'hydro_mw': 'sum',
            'nuclear_mw': 'sum',
            'solar_mw': 'sum',
            'import_mw': 'sum',
            'export_mw': 'sum',
            'total_demand_mw': 'sum',
            'load_shedding_mw': 'sum',
        }) / 1000  # Convert to GWh

        months = monthly.index
        month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

        # Stacked generation
        ax.bar(months, monthly['hydro_mw'], color='#1565C0', label='Hydro', width=0.7)
        ax.bar(months, monthly['nuclear_mw'], bottom=monthly['hydro_mw'],
               color='#7B1FA2', label='Nuclear', width=0.7)
        bottom2 = monthly['hydro_mw'] + monthly['nuclear_mw']
        ax.bar(months, monthly['solar_mw'], bottom=bottom2,
               color='#FFC107', label='Solar', width=0.7)
        bottom3 = bottom2 + monthly['solar_mw']
        ax.bar(months, monthly['import_mw'], bottom=bottom3,
               color='#E65100', label='Import', width=0.7)

        # Export as negative
        ax.bar(months, -monthly['export_mw'], color='#90CAF9',
               label='Export', width=0.7, alpha=0.7)

        # Demand line
        ax.plot(months, monthly['total_demand_mw'], 'ko-', markersize=4,
                linewidth=1.5, label='Demand', zorder=5)

        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_labels, fontsize=7)
        ax.set_title(SCENARIO_LABELS.get(scenario_name, scenario_name),
                     fontsize=10, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if idx == 0:
            ax.legend(fontsize=7, loc='upper left', ncol=2, framealpha=0.9)

    axes[0].set_ylabel('Monthly energy (GWh)', fontsize=10)
    axes[2].set_ylabel('Monthly energy (GWh)', fontsize=10)

    fig.suptitle('Monthly energy balance by scenario',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'monthly_energy_balance.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: monthly_energy_balance.png")
    plt.show()


def plot_grenland_balance(results_dict, output_dir):
    """Weekly average Grenland area power balance — area chart."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()

    for idx, (scenario_name, df) in enumerate(results_dict.items()):
        ax = axes[idx]
        df_weekly = df.copy()
        df_weekly['timestamp'] = pd.to_datetime(df_weekly['timestamp'])
        df_weekly = df_weekly.set_index('timestamp')

        # Resample to weekly averages
        weekly = df_weekly[['grenland_demand_mw', 'grenland_local_gen_mw']].resample('W').mean()

        ax.fill_between(weekly.index, 0, weekly['grenland_local_gen_mw'],
                        alpha=0.5, color='#1565C0', label='Local generation')
        ax.plot(weekly.index, weekly['grenland_demand_mw'],
                color='#D32F2F', linewidth=1.5, label='Demand')

        # Shade deficit area
        deficit = (weekly['grenland_demand_mw'] - weekly['grenland_local_gen_mw']).clip(lower=0)
        ax.fill_between(weekly.index,
                        weekly['grenland_local_gen_mw'],
                        weekly['grenland_demand_mw'],
                        where=weekly['grenland_demand_mw'] > weekly['grenland_local_gen_mw'],
                        alpha=0.3, color='#E65100', label='Deficit (needs grid)')

        ax.set_title(SCENARIO_LABELS.get(scenario_name, scenario_name),
                     fontsize=10, fontweight='bold')
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        ax.grid(alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if idx == 0:
            ax.legend(fontsize=8, loc='upper left', framealpha=0.9)

    axes[0].set_ylabel('Power (MW)', fontsize=10)
    axes[2].set_ylabel('Power (MW)', fontsize=10)

    fig.suptitle('Grenland area power balance (weekly average)',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'grenland_balance.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: grenland_balance.png")
    plt.show()

# --------------------------------------------------------------------------
# HELPERS (coordinate conversion + shapefile parser)
# --------------------------------------------------------------------------
 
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
        f.seek(24); fl = struct.unpack('>i', f.read(4))[0] * 2; f.seek(100)
        while f.tell() < fl:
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
                records.append({'type': 'Polygon', 'points': pts})
            else: records.append(None)
            f.seek(sp + cl)
    return records


# --------------------------------------------------------------------------
# LOAD EXPORTED NETWORK DATA
# --------------------------------------------------------------------------
 
def load_network_static():
    """Load bus coordinates and line/link definitions from exported CSVs."""
    buses_df = pd.read_csv(RESULTS_DIR / 'network_buses.csv')
    lines_df = pd.read_csv(RESULTS_DIR / 'network_lines.csv')
    links_df = pd.read_csv(RESULTS_DIR / 'network_links.csv')
 
    # Build lat/lon lookup
    bus_latlon = {}
    for _, row in buses_df.iterrows():
        if row['x_utm'] != 0 and row['y_utm'] != 0:
            lat, lon = utm33_to_latlon(row['x_utm'], row['y_utm'])
            bus_latlon[row['bus']] = (lat, lon)
 
    return buses_df, lines_df, links_df, bus_latlon
 
 
def load_line_flows(scenario_name):
    """Load exported line flow CSV for a scenario."""
    filepath = RESULTS_DIR / f'line_flows_{scenario_name}.csv'
    if not filepath.exists():
        print(f"  WARNING: {filepath.name} not found")
        return None
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    return df
 
 
def load_kommune_polys():
    """Load Telemark kommune boundary polygons."""
    rows = []
    with open(KOMMUNE_CSV_PATH, 'r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rows.append({'name': r.get('kommune', '').strip(),
                         'fy': r.get('fyNr', '').strip()})
    geoms = read_shp(KOMMUNE_SHP_PATH)
    polys = []
    for i, a in enumerate(rows):
        if a['fy'] == '40' and i < len(geoms) and geoms[i]:
            lls = [utm33_to_latlon(p[0], p[1]) for p in geoms[i]['points']]
            polys.append({'name': a['name'],
                          'lats': [l[0] for l in lls],
                          'lons': [l[1] for l in lls]})
    return polys
 
 
# --------------------------------------------------------------------------
# LINE LOADING MAP PLOT
# --------------------------------------------------------------------------
 
def plot_line_loading_map(scenario_name, snapshot_idx=0,
                          output_path=None, figsize=(14, 16),
                          show_arrows=True, min_arrow_loading=0.15,
                          major_labels_only=True):
    """
    Plot full Telemark network map with lines colored by loading and
    directional flow arrows. Reads from exported CSVs — no OPF needed.

    Parameters
    ----------
    scenario_name : str — e.g. '2_increased_demand'
    snapshot_idx : int — hour index (0-8783)
    output_path : str — save path
    show_arrows : bool — draw flow direction arrows
    min_arrow_loading : float — minimum loading to draw arrow (0-1)
    major_labels_only : bool — label only major stations
    """
 
    # --- Load data ---
    buses_df, lines_df, links_df, bus_latlon = load_network_static()
    line_flows = load_line_flows(scenario_name)
    kommune_polys = load_kommune_polys()
 
    if line_flows is None:
        return
 
    snapshot = line_flows.index[snapshot_idx]
    label = SCENARIO_LABELS.get(scenario_name, scenario_name)
    print(f"\n  Line loading map: {label} — {str(snapshot)[:16]}")
 
    # --- Compute loading per line ---
    line_data = {}
    for _, row in lines_df.iterrows():
        line_name = row['line']
        s_nom = row['s_nom']
        bus0, bus1 = row['bus0'], row['bus1']
 
        if line_name in line_flows.columns:
            p0 = line_flows.loc[snapshot, line_name]
        else:
            p0 = 0
 
        loading = abs(p0) / s_nom if s_nom > 0 else 0
        v = VOLTAGE_MAP.get(int(s_nom), 132)
 
        line_data[line_name] = {
            'bus0': bus0, 'bus1': bus1, 's_nom': s_nom,
            'p0': p0, 'loading': loading, 'voltage': v,
        }
 
    # --- Figure ---
    fig, ax = plt.subplots(1, 1, figsize=figsize)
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
 
    # --- Draw lines colored by loading ---
    for line_name, ld in line_data.items():
        bus0, bus1 = ld['bus0'], ld['bus1']
        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue
 
        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]
        loading = ld['loading']
        v = ld['voltage']
        base_width = VOLTAGE_WIDTHS.get(v, 1.0)
 
        # Color + width by loading
        if loading >= 0.9:
            color, width, alpha = '#C62828', base_width * 2.5, 0.9
        elif loading >= 0.7:
            color, width, alpha = '#EF6C00', base_width * 1.8, 0.8
        elif loading >= 0.5:
            color, width, alpha = '#F9A825', base_width * 1.4, 0.7
        elif loading >= 0.2:
            color, width, alpha = '#4CAF50', base_width * 1.0, 0.6
        else:
            color, width, alpha = '#A5D6A7', base_width * 0.7, 0.4
 
        ax.plot([lon0, lon1], [lat0, lat1], color=color,
                linewidth=width, alpha=alpha, zorder=3,
                solid_capstyle='round')
 
    # --- Transformer links (dashed, faint) ---
    for _, row in links_df.iterrows():
        bus0, bus1 = row['bus0'], row['bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                    linewidth=0.4, linestyle='--', alpha=0.3, zorder=2)
 
    # --- Flow arrows ---
    if show_arrows:
        for line_name, ld in line_data.items():
            bus0, bus1 = ld['bus0'], ld['bus1']
            if bus0 not in bus_latlon or bus1 not in bus_latlon:
                continue
            if ld['loading'] < min_arrow_loading:
                continue
 
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            p0 = ld['p0']
 
            if abs(p0) < 1e-6:
                continue
 
            # Direction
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
            half = 0.5 * arrow_len
 
            mid_lon = 0.5 * (s_lon + e_lon)
            mid_lat = 0.5 * (s_lat + e_lat)
 
            arrow = FancyArrowPatch(
                (mid_lon - ux * half, mid_lat - uy * half),
                (mid_lon + ux * half, mid_lat + uy * half),
                arrowstyle='-|>', mutation_scale=12,
                linewidth=1.2, color='#4A4A4A', alpha=0.7,
                zorder=8, shrinkA=0, shrinkB=0)
            ax.add_patch(arrow)
 
    # --- Bus markers ---
    major_stations = [
        'Rød', 'Porsgrunn', 'Bamble', 'Grenland', 'Tokke', 'Vinje',
        'Songa', 'Kjela', 'Rjukan', 'Vemorktoppen', 'Flatin', 'Hauen',
        'Nordagutu', 'Eidsborg', 'Hjartdøla', 'Einangsmoen',
        'Herøy', 'Brevik', 'Sørtveit', 'TINNESGATA', 'Hovholt',
    ]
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
            if display in major_stations and display not in labeled:
                labeled.add(display)
                ax.annotate(display, (lon, lat),
                            fontsize=6, fontweight='bold', color='#212121',
                            textcoords='offset points', xytext=(5, -6),
                            bbox=dict(boxstyle='round,pad=0.15',
                                      facecolor='white', edgecolor='none',
                                      alpha=0.8),
                            zorder=9)
 
    # --- Legend ---
    import matplotlib.lines as mlines
    legend_elements = [
        mlines.Line2D([], [], color='#A5D6A7', lw=1.5, label='< 20%'),
        mlines.Line2D([], [], color='#4CAF50', lw=2.0, label='20–50%'),
        mlines.Line2D([], [], color='#F9A825', lw=2.5, label='50–70%'),
        mlines.Line2D([], [], color='#EF6C00', lw=3.0, label='70–90%'),
        mlines.Line2D([], [], color='#C62828', lw=3.5, label='> 90%'),
        mlines.Line2D([], [], color='none', label=''),
        mlines.Line2D([], [], marker='s', color='w', markerfacecolor='#212121',
                      markersize=5, label='Station'),
        mlines.Line2D([], [], marker='^', color='w', markerfacecolor='#FF5722',
                      markersize=5, label='External bus'),
    ]
    if show_arrows:
        legend_elements.insert(5, FancyArrowPatch(
            (0, 0), (1, 0), arrowstyle='-|>', mutation_scale=10,
            linewidth=1.2, color='#4A4A4A'))
        # Can't easily add FancyArrow to legend, use a Line2D instead
        legend_elements[5] = mlines.Line2D(
            [], [], color='#4A4A4A', lw=1.2, marker='>', markersize=5,
            label='Power flow direction')
 
    ax.legend(handles=legend_elements, loc='lower left', fontsize=7.5,
              framealpha=0.95, edgecolor='#CCCCCC',
              title='Line loading', title_fontsize=8.5)
 
    # --- Title ---
    snap_str = str(snapshot)[:16]
    ax.set_title(f'Telemark Power Grid — Line Loading\n'
                 f'{label} — {snap_str}',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.tick_params(labelsize=8)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"    Saved: {output_path}")
    plt.show()
    return fig, ax


def plot_grenland_line_loading(scenario_name, snapshot_idx=0,
                                output_path=None, figsize=(12, 10),
                                show_arrows=True, min_arrow_loading=0.15):
    """
    Zoomed line loading map for the Grenland area.
    Standalone function to avoid aspect/scaling issues with the full map.
    """
    xlim = (9.2, 9.85)
    ylim = (58.98, 59.33)

    buses_df, lines_df, links_df, bus_latlon = load_network_static()
    line_flows = load_line_flows(scenario_name)
    kommune_polys = load_kommune_polys()

    if line_flows is None:
        return

    snapshot = line_flows.index[snapshot_idx]
    label = SCENARIO_LABELS.get(scenario_name, scenario_name)
    print(f"\n  Grenland line loading: {label} — {str(snapshot)[:16]}")

    # Compute loading per line
    line_data = {}
    for _, row in lines_df.iterrows():
        line_name = row['line']
        s_nom = row['s_nom']
        bus0, bus1 = row['bus0'], row['bus1']
        p0 = line_flows.loc[snapshot, line_name] if line_name in line_flows.columns else 0
        loading = abs(p0) / s_nom if s_nom > 0 else 0
        v = VOLTAGE_MAP.get(int(s_nom), 132)
        line_data[line_name] = {
            'bus0': bus0, 'bus1': bus1, 's_nom': s_nom,
            'p0': p0, 'loading': loading, 'voltage': v,
        }

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.set_facecolor('#F5F5F5')

    mean_lat = np.mean(ylim)
    lon_correction = np.cos(np.deg2rad(mean_lat))
    ax.set_aspect(1.0 / lon_correction)

    # Kommune boundaries
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                edgecolor='#BDBDBD', linewidth=0.5, zorder=1)

    # Lines colored by loading
    for line_name, ld in line_data.items():
        bus0, bus1 = ld['bus0'], ld['bus1']
        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue
        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]
        loading = ld['loading']
        v = ld['voltage']
        base_width = VOLTAGE_WIDTHS.get(v, 1.0)

        if loading >= 0.9:
            color, width, alpha = '#C62828', base_width * 2.5, 0.9
        elif loading >= 0.7:
            color, width, alpha = '#EF6C00', base_width * 1.8, 0.8
        elif loading >= 0.5:
            color, width, alpha = '#F9A825', base_width * 1.4, 0.7
        elif loading >= 0.2:
            color, width, alpha = '#4CAF50', base_width * 1.0, 0.6
        else:
            color, width, alpha = '#A5D6A7', base_width * 0.7, 0.4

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

    # Flow arrows
    if show_arrows:
        for line_name, ld in line_data.items():
            bus0, bus1 = ld['bus0'], ld['bus1']
            if bus0 not in bus_latlon or bus1 not in bus_latlon:
                continue
            if ld['loading'] < min_arrow_loading:
                continue
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            p0 = ld['p0']
            if abs(p0) < 1e-6:
                continue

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
            half = 0.5 * arrow_len
            mid_lon = 0.5 * (s_lon + e_lon)
            mid_lat = 0.5 * (s_lat + e_lat)

            arrow = FancyArrowPatch(
                (mid_lon - ux * half, mid_lat - uy * half),
                (mid_lon + ux * half, mid_lat + uy * half),
                arrowstyle='-|>', mutation_scale=12,
                linewidth=1.2, color='#4A4A4A', alpha=0.7,
                zorder=8, shrinkA=0, shrinkB=0)
            ax.add_patch(arrow)

    # Bus markers and labels
    major_stations = [
        'Rød', 'Gromstul', 'Porsgrunn', 'Grenland', 'Bamble',
        'Herøy', 'Herøya_1', 'Herøya_2a', 'Herøya_2b', 'Herøya_3',
        'Knardalstrand', 'Roligheten', 'Brevik', 'Sørtveit',
        'Hovholt', 'Nordagutu', 'Hauen',
    ]
    labeled = set()
    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3,
                    alpha=0.6, zorder=5)
        else:
            ax.plot(lon, lat, 's', color='#212121', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)
            display = re.sub(r'_(420|300|145|132|66)$', '', bus)
            if display in major_stations and display not in labeled:
                labeled.add(display)
                ax.annotate(display, (lon, lat),
                            fontsize=7, fontweight='bold', color='#212121',
                            textcoords='offset points', xytext=(5, -6),
                            bbox=dict(boxstyle='round,pad=0.15',
                                      facecolor='white', edgecolor='none',
                                      alpha=0.8),
                            zorder=9)

    # Legend
    import matplotlib.lines as mlines
    legend_elements = [
        mlines.Line2D([], [], color='#A5D6A7', lw=1.5, label='< 20%'),
        mlines.Line2D([], [], color='#4CAF50', lw=2.0, label='20–50%'),
        mlines.Line2D([], [], color='#F9A825', lw=2.5, label='50–70%'),
        mlines.Line2D([], [], color='#EF6C00', lw=3.0, label='70–90%'),
        mlines.Line2D([], [], color='#C62828', lw=3.5, label='> 90%'),
        mlines.Line2D([], [], color='#4A4A4A', lw=1.2, marker='>', markersize=5,
                      label='Power flow direction'),
        mlines.Line2D([], [], marker='s', color='w', markerfacecolor='#212121',
                      markersize=5, label='Station'),
        mlines.Line2D([], [], marker='^', color='w', markerfacecolor='#FF5722',
                      markersize=5, label='External bus'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=7.5,
              framealpha=0.95, edgecolor='#CCCCCC',
              title='Line loading', title_fontsize=8.5)

    snap_str = str(snapshot)[:16]
    ax.set_title(f'Grenland Area — Line Loading\n'
                 f'{label} — {snap_str}',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.tick_params(labelsize=8)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"    Saved: {output_path}")
    plt.show()
    return fig, ax


#New plots

def load_dispatch_inputs():
    """Load metadata + hourly dispatch/load CSVs needed for Grenland source plots."""
    metadata_dir = BASE_DIR / "telemark_loaded_network"

    generators = pd.read_csv(metadata_dir / "generators.csv", index_col=0)
    loads = pd.read_csv(metadata_dir / "loads.csv", index_col=0)

    gen_dispatch = {}
    load_dispatch = {}

    for scenario_name in PLOT_SCENARIOS:
        gfile = RESULTS_DIR / f"generators-p_{scenario_name}.csv"
        lfile = BASE_DIR / "scenarios" / scenario_name / "loads-p_set.csv"

        if not gfile.exists():
            print(f"WARNING: Missing {gfile}")
            continue
        if not lfile.exists():
            print(f"WARNING: Missing {lfile}")
            continue

        gdf = pd.read_csv(gfile)
        ldf = pd.read_csv(lfile, index_col=0)

        # --- generators-p_*.csv ---
        if 'snapshot' in gdf.columns:
            gdf = gdf.rename(columns={'snapshot': 'timestamp'})
        elif 'Unnamed: 0' in gdf.columns:
            gdf = gdf.rename(columns={'Unnamed: 0': 'timestamp'})

        gdf['timestamp'] = pd.to_datetime(gdf['timestamp'])

        # --- loads-p_set.csv ---
        # In PyPSA exports, snapshots are usually stored as the index
        ldf.index = pd.to_datetime(ldf.index)
        ldf = ldf.reset_index().rename(columns={'index': 'timestamp'})

        gen_dispatch[scenario_name] = gdf
        load_dispatch[scenario_name] = ldf

        print(f"Loaded {gfile.name}: {gdf.shape}")
        print(f"Loaded {scenario_name}/loads-p_set.csv: {ldf.shape}")

    return generators, loads, gen_dispatch, load_dispatch


def get_grenland_generators(generators_df):
    """Return Grenland generators split by carrier."""
    g = generators_df.copy()
    g = g[g['bus'].isin(GRENLAND_BUSES)]

    hydro = g[g['carrier'] == 'hydro'].index.tolist()
    solar = g[g['carrier'] == 'solar'].index.tolist()
    nuclear = g[g['carrier'] == 'nuclear'].index.tolist()

    return {
        'hydro': hydro,
        'solar': solar,
        'nuclear': nuclear,
    }


def get_grenland_loads(loads_df):
    """Return load names connected to Grenland buses."""
    l = loads_df.copy()
    l = l[l['bus'].isin(GRENLAND_BUSES)]
    return l.index.tolist()


def build_grenland_supply_timeseries(generators_df, loads_df, gen_dispatch_dict, load_dispatch_dict):
    """
    Build Grenland hourly supply breakdown per scenario:
    demand, local hydro, local solar, local nuclear,
    and residual supply from outside Grenland.
    """
    grenland_gens = get_grenland_generators(generators_df)
    grenland_loads = get_grenland_loads(loads_df)

    out = {}

    for scenario_name in PLOT_SCENARIOS:
        if scenario_name not in gen_dispatch_dict or scenario_name not in load_dispatch_dict:
            continue

        gdf = gen_dispatch_dict[scenario_name].copy()
        ldf = load_dispatch_dict[scenario_name].copy()

        hydro_cols = [c for c in grenland_gens['hydro'] if c in gdf.columns]
        solar_cols = [c for c in grenland_gens['solar'] if c in gdf.columns]
        nuclear_cols = [c for c in grenland_gens['nuclear'] if c in gdf.columns]
        load_cols = [c for c in grenland_loads if c in ldf.columns]

        local_hydro = gdf[hydro_cols].sum(axis=1) if hydro_cols else pd.Series(0.0, index=gdf.index)
        local_solar = gdf[solar_cols].sum(axis=1) if solar_cols else pd.Series(0.0, index=gdf.index)
        local_nuclear = gdf[nuclear_cols].sum(axis=1) if nuclear_cols else pd.Series(0.0, index=gdf.index)
        demand = ldf[load_cols].sum(axis=1) if load_cols else pd.Series(0.0, index=ldf.index)

        local_gen = local_hydro + local_solar + local_nuclear
        outside_supply = (demand - local_gen).clip(lower=0)

        df = pd.DataFrame({
            'timestamp': gdf['timestamp'].values,
            'Demand': demand.values,
            'Local hydro': local_hydro.values,
            'Local solar': local_solar.values,
            'Local nuclear': local_nuclear.values,
            'Supply from outside Grenland': outside_supply.values,
        })

        out[scenario_name] = df

    return out


def find_grenland_extreme_hours(grenland_results_dict, reference_scenario='2_increased_demand'):
    """Find least-demand and peak-demand hour based on Grenland demand."""
    df = grenland_results_dict[reference_scenario].copy()

    peak_idx = df['Demand'].idxmax()
    low_idx = df['Demand'].idxmin()

    return {
        'low': {
            'idx': low_idx,
            'timestamp': df.loc[low_idx, 'timestamp'],
        },
        'peak': {
            'idx': peak_idx,
            'timestamp': df.loc[peak_idx, 'timestamp'],
        },
    }


def plot_grenland_supply_extremes(grenland_results_dict, extreme_hours, output_dir):
    """
    Plot 2x3 daily stacked supply charts:
    - top row: day containing least-demand hour
    - bottom row: day containing peak-demand hour
    - columns: selected scenarios

    This plot shows local Grenland generation and residual supply
    from outside the Grenland area.
    """

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    row_keys = ['low', 'peak']
    row_titles = ['Least-demand day', 'Peak-demand day']

    for col, scenario_name in enumerate(PLOT_SCENARIOS):
        df = grenland_results_dict[scenario_name].copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)

        for row, row_key in enumerate(row_keys):
            ax = axes[row, col]

            target_ts = pd.to_datetime(extreme_hours[row_key]['timestamp'])
            day_start = target_ts.normalize()
            day_end = day_start + pd.Timedelta(days=1)

            day_df = df[(df['timestamp'] >= day_start) & (df['timestamp'] < day_end)].copy()

            if day_df.empty:
                ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes)
                continue

            x = np.arange(len(day_df))

            local_hydro = day_df['Local hydro'].values
            local_solar = day_df['Local solar'].values
            local_nuclear = day_df['Local nuclear'].values
            outside_supply = day_df['Supply from outside Grenland'].values
            demand = day_df['Demand'].values

            if row == 0 and col == 0:
                ax.stackplot(
                    x,
                    local_hydro,
                    local_solar,
                    local_nuclear,
                    outside_supply,
                    labels=[
                        'Local hydro',
                        'Local solar',
                        'Local nuclear',
                        'Supply from outside Grenland'
                    ],
                    colors=[
                        SOURCE_COLORS['Local hydro'],
                        SOURCE_COLORS['Local solar'],
                        SOURCE_COLORS['Local nuclear'],
                        SOURCE_COLORS['Supply from outside Grenland'],
                    ],
                    alpha=0.95
                )
            else:
                ax.stackplot(
                    x,
                    local_hydro,
                    local_solar,
                    local_nuclear,
                    outside_supply,
                    colors=[
                        SOURCE_COLORS['Local hydro'],
                        SOURCE_COLORS['Local solar'],
                        SOURCE_COLORS['Local nuclear'],
                        SOURCE_COLORS['Supply from outside Grenland'],
                    ],
                    alpha=0.95
                )

            ax.plot(
                x, demand,
                color='black',
                linestyle='--',
                linewidth=1.6,
                label='Demand' if (row == 0 and col == 0) else None,
                zorder=5
            )

            hour_labels = [ts.strftime('%H:%M') for ts in day_df['timestamp']]
            tick_idx = np.arange(0, len(day_df), 3)
            ax.set_xticks(tick_idx)
            ax.set_xticklabels([hour_labels[i] for i in tick_idx], rotation=45, fontsize=8)

            if row == 0:
                ax.set_title(SCENARIO_LABELS[scenario_name], fontsize=11, fontweight='bold')

            if col == 0:
                ax.set_ylabel(f"{row_titles[row]}\nPower (MW)", fontsize=10)

            date_str = day_start.strftime('%d %b')
            ax.text(
                0.02, 0.95,
                date_str,
                transform=ax.transAxes,
                ha='left', va='top',
                fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.8)
            )

            ax.grid(axis='y', alpha=0.3)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, framealpha=0.95, fontsize=10)

    fig.suptitle(
        'Grenland area hourly supply mix on least-demand and peak-demand day',
        fontsize=15,
        fontweight='bold',
        y=0.98
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(
        os.path.join(output_dir, 'plots', 'grenland_supply_extreme_days.png'),
        dpi=200,
        bbox_inches='tight',
        facecolor='white'
    )
    print("  Saved: grenland_supply_extreme_days.png")
    plt.show()

# --------------------------------------------------------------------------
# CONGESTION HEATMAP
# --------------------------------------------------------------------------

def plot_congestion_heatmap(scenario_name, output_path=None, figsize=(14, 16)):
    """
    Plot network map with lines colored by congestion frequency.
    Shows what fraction of the year each line exceeds 70% and 90% loading.
    """
    import matplotlib.lines as mlines

    buses_df, lines_df, links_df, bus_latlon = load_network_static()
    kommune_polys = load_kommune_polys()
    label = SCENARIO_LABELS.get(scenario_name, scenario_name)

    # Load full-year line flows
    flows_path = RESULTS_DIR / f'lines-p0_{scenario_name}.csv'
    if not flows_path.exists():
        print(f"  WARNING: {flows_path.name} not found")
        return
    flows = pd.read_csv(flows_path, index_col=0)
    n_hours = len(flows)
    print(f"\n  Congestion heatmap: {label} — {n_hours} hours")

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
            max_loading = loading.max()
            mean_loading = loading.mean()
        else:
            pct_above_90 = 0
            pct_above_70 = 0
            max_loading = 0
            mean_loading = 0

        line_data[line_name] = {
            'bus0': bus0, 'bus1': bus1, 's_nom': s_nom, 'voltage': v,
            'pct_above_90': pct_above_90, 'pct_above_70': pct_above_70,
            'max_loading': max_loading, 'mean_loading': mean_loading,
        }

    # Print summary of congested lines
    congested = [(n, d) for n, d in line_data.items() if d['pct_above_70'] > 0.01]
    congested.sort(key=lambda x: x[1]['pct_above_90'], reverse=True)
    if congested:
        print(f"    Lines exceeding 70% loading:")
        for name, d in congested:
            print(f"      {name:45s}  >90%: {d['pct_above_90']:5.1%}  "
                  f">70%: {d['pct_above_70']:5.1%}  "
                  f"max: {d['max_loading']:.1%}  mean: {d['mean_loading']:.1%}")

    # --- Figure ---
    fig, ax = plt.subplots(1, 1, figsize=figsize)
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

    # --- Draw lines colored by congestion frequency ---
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

        # Color by congestion frequency
        if pct90 >= 0.50:
            color, width, alpha = '#B71C1C', base_width * 3.0, 0.95   # dark red
        elif pct90 >= 0.10:
            color, width, alpha = '#D32F2F', base_width * 2.5, 0.90   # red
        elif pct90 >= 0.01:
            color, width, alpha = '#EF6C00', base_width * 2.0, 0.85   # orange
        elif pct70 >= 0.10:
            color, width, alpha = '#F9A825', base_width * 1.6, 0.75   # yellow
        elif pct70 >= 0.01:
            color, width, alpha = '#FFD54F', base_width * 1.3, 0.65   # light yellow
        else:
            color, width, alpha = '#A5D6A7', base_width * 0.7, 0.35   # green (uncongested)

        ax.plot([lon0, lon1], [lat0, lat1], color=color,
                linewidth=width, alpha=alpha, zorder=3,
                solid_capstyle='round')

        # Annotate heavily congested lines with percentage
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
    major_stations = [
        'Rød', 'Porsgrunn', 'Bamble', 'Grenland', 'Tokke', 'Vinje',
        'Songa', 'Kjela', 'Rjukan', 'Vemorktoppen', 'Flatin', 'Hauen',
        'Nordagutu', 'Eidsborg', 'Hjartdøla', 'Einangsmoen',
        'Herøy', 'Brevik', 'Sørtveit', 'TINNESGATA', 'Hovholt',
        'Gromstul', 'Knardalstrand', 'Roligheten', 'Såheim', 'Mår',
    ]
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
            if display in major_stations and display not in labeled:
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
        mlines.Line2D([], [], color='#B71C1C', lw=3.5, label='>90% loading ≥50% of hours'),
        mlines.Line2D([], [], color='#D32F2F', lw=3.0, label='>90% loading 10–50% of hours'),
        mlines.Line2D([], [], color='#EF6C00', lw=2.5, label='>90% loading 1–10% of hours'),
        mlines.Line2D([], [], color='#F9A825', lw=2.0, label='>70% loading ≥10% of hours'),
        mlines.Line2D([], [], color='#FFD54F', lw=1.5, label='>70% loading 1–10% of hours'),
        mlines.Line2D([], [], color='#A5D6A7', lw=1.0, label='No significant congestion'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=7.5,
              framealpha=0.95, edgecolor='#CCCCCC',
              title='Congestion frequency (8,784 hours)', title_fontsize=8.5)

    ax.set_title(f'Telemark Power Grid — Congestion Heatmap\n'
                 f'{label} — Annual frequency of line loading >90%',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.tick_params(labelsize=8)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"    Saved: {output_path}")
    plt.show()
    return fig, ax


# --------------------------------------------------------------------------
# INTERACTIVE CONGESTION HEATMAP (pydeck)
# --------------------------------------------------------------------------

def export_congestion_heatmap_html(scenario_name, output_path=None):
    """
    Export interactive pydeck HTML map with lines colored by congestion
    frequency. Hover over lines for exact loading statistics.
    """
    try:
        import pydeck
    except ImportError:
        print("  pydeck not installed — skipping interactive congestion map")
        return

    buses_df, lines_df, links_df, bus_latlon = load_network_static()
    label = SCENARIO_LABELS.get(scenario_name, scenario_name)

    # Load full-year line flows
    flows_path = RESULTS_DIR / f'lines-p0_{scenario_name}.csv'
    if not flows_path.exists():
        print(f"  WARNING: {flows_path.name} not found")
        return
    flows = pd.read_csv(flows_path, index_col=0)
    n_hours = len(flows)
    print(f"\n  Interactive congestion heatmap: {label} — {n_hours} hours")

    # Build path data with congestion stats
    path_data = []
    for _, row in lines_df.iterrows():
        line_name = row['line']
        s_nom = row['s_nom']
        bus0, bus1 = row['bus0'], row['bus1']

        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue

        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]
        v = VOLTAGE_MAP.get(int(s_nom), 132)

        if line_name in flows.columns and s_nom > 0:
            loading = flows[line_name].abs() / s_nom
            pct90 = float((loading >= 0.9).sum() / n_hours)
            pct70 = float((loading >= 0.7).sum() / n_hours)
            max_ld = float(loading.max())
            mean_ld = float(loading.mean())
        else:
            pct90 = pct70 = max_ld = mean_ld = 0.0

        # Color by congestion frequency (RGB)
        if pct90 >= 0.50:
            color, width = [183, 28, 28], 80
        elif pct90 >= 0.10:
            color, width = [211, 47, 47], 60
        elif pct90 >= 0.01:
            color, width = [239, 108, 0], 45
        elif pct70 >= 0.10:
            color, width = [249, 168, 37], 35
        elif pct70 >= 0.01:
            color, width = [255, 213, 79], 25
        else:
            color, width = [165, 214, 167], 15

        path_data.append({
            'path': [[lon0, lat0], [lon1, lat1]],
            'color': color,
            'width': width,
            'name': line_name,
            'voltage': f'{v} kV',
            'capacity': f'{s_nom:.0f} MW',
            'pct_above_90': f'{pct90:.1%}',
            'pct_above_70': f'{pct70:.1%}',
            'max_loading': f'{max_ld:.1%}',
            'mean_loading': f'{mean_ld:.1%}',
        })

    # Bus scatter data
    bus_data = []
    for bus, (lat, lon) in bus_latlon.items():
        display = re.sub(r'_(420|300|145|132|66)$', '', bus)
        is_ext = bus.startswith('EXT_')
        bus_data.append({
            'position': [lon, lat],
            'name': display,
            'color': [255, 87, 34] if is_ext else [33, 33, 33],
            'radius': 200 if is_ext else 300,
        })

    # Pydeck layers
    line_layer = pydeck.Layer(
        "PathLayer",
        data=path_data,
        get_path="path",
        get_color="color",
        get_width="width",
        width_min_pixels=1,
        pickable=True,
    )
    bus_layer = pydeck.Layer(
        "ScatterplotLayer",
        data=bus_data,
        get_position="position",
        get_fill_color="color",
        get_radius="radius",
        pickable=True,
    )

    # Center view
    all_lats = [lat for lat, lon in bus_latlon.values()]
    all_lons = [lon for lat, lon in bus_latlon.values()]
    view = pydeck.ViewState(
        latitude=np.mean(all_lats), longitude=np.mean(all_lons),
        zoom=8, pitch=0,
    )

    tooltip = {
        "html": "<b>{name}</b><br>"
                "Voltage: {voltage}<br>"
                "Capacity: {capacity}<br>"
                "&gt;90% loading: {pct_above_90}<br>"
                "&gt;70% loading: {pct_above_70}<br>"
                "Max loading: {max_loading}<br>"
                "Mean loading: {mean_loading}",
        "style": {
            "backgroundColor": "white",
            "color": "#333",
            "fontSize": "13px",
            "padding": "8px 12px",
            "borderRadius": "4px",
        },
    }

    deck = pydeck.Deck(
        layers=[line_layer, bus_layer],
        initial_view_state=view,
        tooltip=tooltip,
        map_style="light",
    )

    if output_path is None:
        output_path = str(RESULTS_DIR / f'congestion_{scenario_name}.html')
    deck.to_html(output_path)

    # Inject legend + title
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999;
                background: white; padding: 12px 16px; border-radius: 6px;
                box-shadow: 0 2px 6px rgba(0,0,0,0.3); font-family: Arial, sans-serif;
                font-size: 12px; line-height: 1.9;">
        <b style="font-size: 13px;">Congestion Frequency</b><br>
        <span style="color: #B71C1C;">&#9644;&#9644;</span> &gt;90% loading &ge;50% of hours<br>
        <span style="color: #D32F2F;">&#9644;&#9644;</span> &gt;90% loading 10–50% of hours<br>
        <span style="color: #EF6C00;">&#9644;&#9644;</span> &gt;90% loading 1–10% of hours<br>
        <span style="color: #F9A825;">&#9644;&#9644;</span> &gt;70% loading &ge;10% of hours<br>
        <span style="color: #FFD54F;">&#9644;&#9644;</span> &gt;70% loading 1–10% of hours<br>
        <span style="color: #A5D6A7;">&#9644;&#9644;</span> No significant congestion
    </div>
    <div style="position: fixed; top: 20px; left: 20px; z-index: 9999;
                background: white; padding: 10px 16px; border-radius: 6px;
                box-shadow: 0 2px 6px rgba(0,0,0,0.3); font-family: Arial, sans-serif;
                font-size: 15px; font-weight: bold;">
        SCENARIO_LABEL
    </div>
    """.replace("SCENARIO_LABEL", f"Congestion Heatmap &mdash; {label}")

    with open(output_path, 'r') as f:
        html = f.read()
    html = html.replace('</body>', legend_html + '</body>')
    with open(output_path, 'w') as f:
        f.write(html)

    print(f"    Saved: {output_path}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def plot_spot_price(output_dir):
    """Plot NO2 day-ahead spot price through 2024."""
    import glob
    price_file = glob.glob(str(DATA_DIR / "GUI_ENERGY_PRICES_*.csv"))[0]
    df = pd.read_csv(price_file)
    timestamps = df.iloc[:, 0].str.split(' - ').str[0].str.strip()
    timestamps = timestamps.str.replace(r'\s*\(CES?T\)', '', regex=True)
    df['timestamp'] = pd.to_datetime(timestamps, format='%d/%m/%Y %H:%M:%S')
    df['price'] = pd.to_numeric(df.iloc[:, 3], errors='coerce')
    df = df.dropna(subset=['price']).set_index('timestamp').sort_index()

    # Weekly rolling average for smoothed line
    weekly = df['price'].rolling(168, center=True).mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df.index, df['price'], color='#90CAF9', linewidth=0.3, alpha=0.6,
            label='Hourly price')
    ax.plot(df.index, weekly, color='#1565C0', linewidth=1.5,
            label='7-day rolling average')
    ax.axhline(df['price'].mean(), color='#D32F2F', linestyle='--', linewidth=1,
               label=f'Annual mean ({df["price"].mean():.1f} EUR/MWh)')
    ax.set_xlabel('Date', fontsize=10)
    ax.set_ylabel('Day-ahead price (EUR/MWh)', fontsize=10)
    ax.set_title('NO2 Day-Ahead Spot Price — 2024', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.set_xlim(df.index[0], df.index[-1])
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'spot_price_2024.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    print(f"  Saved: spot_price_2024.png")
    plt.show()


def main():
    print("=" * 60)
    print("TELEMARK POWER GRID - RESULTS PLOTTING")
    print("=" * 60)

    os.makedirs(RESULTS_DIR / "plots", exist_ok=True)

    hourly_results = load_hourly_results()

    if not hourly_results:
        print("No hourly result CSVs found.")
        return
    
    generators_df, loads_df, gen_dispatch_dict, load_dispatch_dict = load_dispatch_inputs()

    grenland_results = build_grenland_supply_timeseries(
        generators_df,
        loads_df,
        gen_dispatch_dict,
        load_dispatch_dict
        )

    extreme_hours = find_grenland_extreme_hours(
        grenland_results,
        reference_scenario='2_increased_demand'
        )
    
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)

    #plot_dispatch_comparison(hourly_results, RESULTS_DIR)
    #plot_import_export_bars(hourly_results, RESULTS_DIR)
    #plot_import_hours(hourly_results, RESULTS_DIR)
    #plot_net_import_duration(hourly_results, RESULTS_DIR)
    plot_monthly_energy_balance(hourly_results, RESULTS_DIR)
    plot_grenland_balance(hourly_results, RESULTS_DIR)
    #plot_grenland_supply_extremes(grenland_results, extreme_hours, RESULTS_DIR)
    
    # Find peak demand hour index
    peak_df = hourly_results.get('2_increased_demand')
    if peak_df is not None:
        peak_idx = peak_df['total_demand_mw'].idxmax()
        print(f"\nPeak demand at row {peak_idx}")

    for scenario_name in SCENARIO_NAMES:
        plot_line_loading_map(
            scenario_name,
            snapshot_idx=peak_idx,
            output_path=str(RESULTS_DIR / 'plots' / f'line_loading_{scenario_name}.png'),
            show_arrows=True,
        )

    for scenario_name in SCENARIO_NAMES:
        plot_grenland_line_loading(
            scenario_name,
            snapshot_idx=peak_idx,
            output_path=str(RESULTS_DIR / 'plots' / f'line_loading_{scenario_name}_grenland.png'),
        )

    # --- Congestion heatmaps (static + interactive) ---
    for scenario_name in SCENARIO_NAMES:
        plot_congestion_heatmap(
            scenario_name,
            output_path=str(RESULTS_DIR / 'plots' / f'congestion_{scenario_name}.png'),
        )
    for scenario_name in SCENARIO_NAMES:
        export_congestion_heatmap_html(
            scenario_name,
            output_path=str(RESULTS_DIR / f'congestion_{scenario_name}.html'),
        )

    # --- Spot price plot ---
    plot_spot_price(RESULTS_DIR / 'plots')

    print("\n" + "=" * 60)
    print("PLOTTING COMPLETE")
    print("=" * 60)
    print(f"\nPlots saved to: {RESULTS_DIR / 'plots'}")


if __name__ == "__main__":
    main()


    


