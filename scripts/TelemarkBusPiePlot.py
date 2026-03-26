# -*- coding: utf-8 -*-
"""
Telemark Power Grid — Bus Pie Chart Network Visualization
==========================================================
Creates a PyPSA-USA style network map where each bus displays a pie chart
showing the composition of demand (industry/business/households) and
generation (hydro/solar/nuclear) at that bus for a given snapshot hour.

Usage:
    # After running TelemarkAnalysis.py, call:
    plot_bus_pie_map(network, snapshot_idx=0, buses_df=buses)

    # Or for a specific scenario from the analysis script:
    plot_bus_pie_map(results['3_colocated_smr'], snapshot_idx=peak_hour)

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
    """Draw a perfectly circular pie chart at (lon, lat).
    
    radius_px is in points (display units), so the pie is always circular
    regardless of axis aspect ratio.
    """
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
# Draw flow arrows
# ============================================================================

def draw_flow_arrows(ax, network, bus_latlon, snapshot, line_loading=None,
                     min_loading_for_arrow=0.15, major_only=False):
    """
    Draw directional arrows on lines based on p0 sign.
    p0 > 0 means flow bus0 -> bus1
    p0 < 0 means flow bus1 -> bus0
    """
    if network.lines_t.p0.empty:
        return

    for line_name in network.lines.index:
        if line_name not in network.lines_t.p0.columns:
            continue

        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']

        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue

        s_nom = network.lines.loc[line_name, 's_nom']
        v = get_line_voltage(s_nom)

        if major_only and v < 300:
            continue

        p0 = network.lines_t.p0.loc[snapshot, line_name]
        loading = 0.0
        if line_loading is not None and line_name in line_loading:
            loading = line_loading[line_name]

        if abs(p0) < 1e-6 or loading < min_loading_for_arrow:
            continue

        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]

        if p0 > 0:
            start_lon, start_lat = lon0, lat0
            end_lon, end_lat = lon1, lat1
        else:
            start_lon, start_lat = lon1, lat1
            end_lon, end_lat = lon0, lat0

        dx = end_lon - start_lon
        dy = end_lat - start_lat
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-9:
            continue

        ux = dx / seg_len
        uy = dy / seg_len

        # Arrow length: short, and never too large relative to the line
        arrow_len = min(0.028, 0.22 * seg_len)
        half_len = 0.5 * arrow_len

        # Put arrow around midpoint
        mid_lon = 0.5 * (start_lon + end_lon)
        mid_lat = 0.5 * (start_lat + end_lat)

        a0_lon = mid_lon - ux * half_len
        a0_lat = mid_lat - uy * half_len
        a1_lon = mid_lon + ux * half_len
        a1_lat = mid_lat + uy * half_len

        arrow = FancyArrowPatch(
            (a0_lon, a0_lat), (a1_lon, a1_lat),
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
# MAIN PLOT
# ============================================================================

def plot_bus_pie_map(network, snapshot_idx=0, scenario_name='',
                     output_path=None, figsize=(16, 18),
                     min_pie_radius=0.012, max_pie_radius=0.065,
                     show_line_loading=True,
                     xlim=None, ylim=None,
                     major_only_arrows=False):
    """
    Plot network map with circular bus pie charts and line loading.
    
    The trick for circular pies on a lat/lon plot: we use the aspect ratio
    to stretch the longitude radius so wedges appear circular.
    """
    snapshot = network.snapshots[snapshot_idx]
    print(f"\n  Plotting bus pie map — snapshot {snapshot_idx}: {snapshot}")

    bus_latlon = get_bus_latlon(network)
    bus_data = aggregate_bus_data(network, snapshot_idx)

    # --- Compute bus totals ---
    bus_totals = {}
    for bus, data in bus_data.items():
        t = max(sum(data['demand'].values()), sum(data['generation'].values()))
        if t > 0.5:
            bus_totals[bus] = t

    if not bus_totals:
        print("    No active buses!"); return

    max_total = max(bus_totals.values())

    def scale_radius(total):
        frac = math.sqrt(total / max_total)
        return min_pie_radius + frac * (max_pie_radius - min_pie_radius)

    # --- Compute line loading for this snapshot ---
    line_loading = {}
    if show_line_loading and not network.lines_t.p0.empty:
        for line_name in network.lines.index:
            if line_name in network.lines_t.p0.columns:
                p0 = abs(network.lines_t.p0.loc[snapshot, line_name])
                s_nom = network.lines.loc[line_name, 's_nom']
                line_loading[line_name] = p0 / s_nom if s_nom > 0 else 0

    # --- Figure setup ---
    kommune_polys = load_kommune_boundaries()
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.set_facecolor('#F5F5F5')

    # Compute aspect ratio for circular correction
    # At ~59.5°N, 1° longitude ≈ cos(59.5°) × 1° latitude
    # aspect = 1  # approximate for Telemark
    # ax.set_aspect(aspect)
    
    # Geographic correction for lon/lat plotting
    # Around Telemark, one degree longitude is shorter than one degree latitude
    mean_lat = np.mean([lat for lat, lon in bus_latlon.values()])
    lon_correction = np.cos(np.deg2rad(mean_lat))

    # Safety guard
    if lon_correction <= 0 or np.isnan(lon_correction):
        lon_correction = np.cos(np.deg2rad(59.5))

    # Make map distances look correct
    ax.set_aspect(1.0 / lon_correction)

    # Kommune boundaries
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                edgecolor='#BDBDBD', linewidth=0.5, zorder=1)

    # --- Draw lines with loading ---
    for line_name in network.lines.index:
        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']
        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue

        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]
        s_nom = network.lines.loc[line_name, 's_nom']
        v = get_line_voltage(s_nom)

        loading = line_loading.get(line_name, 0)

        if show_line_loading and loading > 0:
            # Color by loading: green → yellow → red
            if loading >= 0.9:
                lcolor = '#C62828'    # Dark red
                lwidth = VOLTAGE_WIDTHS.get(v, 0.8) * 2.0
                lalpha = 0.85
            elif loading >= 0.7:
                lcolor = '#EF6C00'    # Orange
                lwidth = VOLTAGE_WIDTHS.get(v, 0.8) * 1.5
                lalpha = 0.7
            elif loading >= 0.5:
                lcolor = '#F9A825'    # Yellow
                lwidth = VOLTAGE_WIDTHS.get(v, 0.8) * 1.2
                lalpha = 0.6
            else:
                lcolor = '#4CAF50'    # Green
                lwidth = VOLTAGE_WIDTHS.get(v, 0.8)
                lalpha = 0.4
        else:
            lcolor = VOLTAGE_COLORS.get(v, '#BDBDBD')
            lwidth = VOLTAGE_WIDTHS.get(v, 0.8)
            lalpha = 0.35

        ax.plot([lon0, lon1], [lat0, lat1], color=lcolor,
                linewidth=lwidth, alpha=lalpha, zorder=2,
                solid_capstyle='round')

    # Transformer links (dashed, faint)
    for link_name in network.links.index:
        bus0 = network.links.loc[link_name, 'bus0']
        bus1 = network.links.loc[link_name, 'bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                    linewidth=0.4, linestyle='--', alpha=0.25, zorder=2)
    
    draw_flow_arrows(
        ax, network, bus_latlon, snapshot,
        line_loading=line_loading,
        min_loading_for_arrow=0.15,
        major_only=major_only_arrows
        )
    
    
    # --- Draw pie charts (largest first so small ones on top) ---
    sorted_buses = sorted(bus_totals.items(), key=lambda x: -x[1])

    for bus, total in sorted_buses:
        if bus not in bus_latlon: continue
        lat, lon = bus_latlon[bus]
        data = bus_data[bus]
        #r_lat = scale_radius(total)         # radius in latitude degrees
        #r_lon = r_lat / aspect              # squash horizontally for display

        r_lat = scale_radius(total)         # radius in latitude degrees
        r_lon = r_lat / lon_correction      # wider in lon so pie looks circular on map

        # Build slices
        sizes, colors = [], []
        for cat in ['industry', 'datacenter', 'business', 'households', 'other']:
            val = data['demand'].get(cat, 0)
            if val > 0.1:
                sizes.append(val); colors.append(CATEGORY_COLORS[cat])
        for cat in ['hydro', 'nuclear', 'solar', 'external']:
            val = data['generation'].get(cat, 0)
            if val > 0.1:
                sizes.append(val); colors.append(CATEGORY_COLORS[cat])

        if not sizes: continue

        # Draw wedges with elliptical correction so they LOOK circular
        total_val = sum(sizes)
        start_angle = 90
        for size, color in zip(sizes, colors):
            if size <= 0: continue
            angle = 360 * size / total_val
            theta1 = start_angle - angle
            theta2 = start_angle

            # Use an Ellipse-based wedge approach:
            # Draw arc manually as a filled polygon
            n_pts = max(4, int(angle / 3))
            angles_rad = np.linspace(math.radians(theta1), math.radians(theta2), n_pts)
            xs = [lon] + [lon + r_lon * math.cos(a) for a in angles_rad] + [lon]
            ys = [lat] + [lat + r_lat * math.sin(a) for a in angles_rad] + [lat]

            ax.fill(xs, ys, facecolor=color, edgecolor='white',
                    linewidth=0.4, zorder=10)
            start_angle -= angle

    # --- Labels for major buses ---
    major_buses = [
        'Rød_132', 'Porsgrunn_132', 'Grenland_420', 'Herøy_132',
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

    # --- Legend ---
    legend_demand = [
        mpatches.Patch(fc=COLOR_INDUSTRY, ec='white', label='Industry'),
        mpatches.Patch(fc=COLOR_DATACENTER, ec='white', label='Datacenter'),
        mpatches.Patch(fc=COLOR_BUSINESS, ec='white', label='Business'),
        mpatches.Patch(fc=COLOR_HOUSEHOLDS, ec='white', label='Households'),
    ]
    legend_gen = [
        mpatches.Patch(fc=COLOR_HYDRO, ec='white', label='Hydro'),
        mpatches.Patch(fc=COLOR_NUCLEAR, ec='white', label='Nuclear'),
        mpatches.Patch(fc=COLOR_SOLAR, ec='white', label='Solar'),
    ]
    legend_lines = [
        mlines.Line2D([], [], color='#4CAF50', lw=1.5, label='<50% loaded'),
        mlines.Line2D([], [], color='#F9A825', lw=2.0, label='50-70%'),
        mlines.Line2D([], [], color='#EF6C00', lw=2.5, label='70-90%'),
        mlines.Line2D([], [], color='#C62828', lw=3.0, label='>90%'),
    ]

    # Two-column legend
    all_handles = legend_demand + legend_gen + [
        mlines.Line2D([], [], color='none', label=''),  # spacer
    ] + legend_lines

    leg = ax.legend(handles=all_handles, loc='lower left', fontsize=7,
                    framealpha=0.95, edgecolor='#CCCCCC',
                    title='  Demand              Generation          Line loading',
                    title_fontsize=7.5, ncol=3, columnspacing=1.2,
                    handlelength=1.2, handleheight=1.0)

    # --- Title ---
    snap_str = str(snapshot)[:16]
    title = 'Telemark Power Grid — Bus Dispatch Snapshot'
    if scenario_name:
        title += f'\n{scenario_name} — Hour: {snap_str}'
    else:
        title += f'\nHour: {snap_str}'

    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.tick_params(labelsize=8)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"    Saved: {output_path}")
    plt.show()
    return fig, ax


