# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Topology Plotting
========================================
Master Thesis Project

Loads the exported PyPSA network from telemark_pypsa_export/ and produces
geographic topology plots without rebuilding the network from NVE data.

Plots:
  1. Full Telemark network overview (current + future)
  2. Grenland area zoom
  3. Herøya area zoom
  4. Gromstul/Rød area zoom
  5. Vemorktoppen/Rjukan area zoom
  6. Grid change map (current → future, new/upgraded lines highlighted)

Author: Daniel James Whiting
Date: 2026
"""

import pypsa
import pandas as pd
import numpy as np
import struct
import csv
import re
import math
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

warnings.filterwarnings('ignore')

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
DATA_DIR = BASE_DIR / "data"
NETWORK_DIR = BASE_DIR / "telemark_pypsa_export"
FUTURE_NETWORK_DIR = BASE_DIR / "telemark_loaded_network_future"

HYDRO_CSV = DATA_DIR / "Vannkraftverk.csv"
HYDRO_SHP = DATA_DIR / "Vannkraftverk.shp"
KOMMUNE_CSV = DATA_DIR / "Kommunegrense_N250.csv"
KOMMUNE_SHP = DATA_DIR / "Kommunegrense_N250.shp"

# --------------------------------------------------------------------------
# SHAPEFILE READER
# --------------------------------------------------------------------------

def read_shp(filepath):
    """Parse a .shp file. Returns list of geometry dicts."""
    records = []
    with open(filepath, 'rb') as f:
        file_code = struct.unpack('>i', f.read(4))[0]
        assert file_code == 9994, f"Not a valid shapefile: {filepath}"
        f.seek(24)
        file_length = struct.unpack('>i', f.read(4))[0] * 2
        f.seek(32)
        shape_type = struct.unpack('<i', f.read(4))[0]
        f.seek(100)

        while f.tell() < file_length:
            rec_num = struct.unpack('>i', f.read(4))[0]
            content_len = struct.unpack('>i', f.read(4))[0] * 2
            start_pos = f.tell()
            st = struct.unpack('<i', f.read(4))[0]

            if st == 0:
                records.append(None)
            elif st == 1:  # Point
                x, y = struct.unpack('<2d', f.read(16))
                records.append({'type': 'Point', 'x': x, 'y': y})
            elif st in (3, 5):  # Polyline or Polygon
                _bbox = struct.unpack('<4d', f.read(32))
                num_parts = struct.unpack('<i', f.read(4))[0]
                num_points = struct.unpack('<i', f.read(4))[0]
                parts = list(struct.unpack(f'<{num_parts}i', f.read(4 * num_parts)))
                points = []
                for _ in range(num_points):
                    x, y = struct.unpack('<2d', f.read(16))
                    points.append((x, y))
                records.append({
                    'type': 'Polyline' if st == 3 else 'Polygon',
                    'parts': parts,
                    'points': points,
                })
            else:
                records.append(None)
            f.seek(start_pos + content_len)
    return records

# --------------------------------------------------------------------------
# COORDINATE CONVERSION
# --------------------------------------------------------------------------

def utm33_to_latlon(x, y):
    """Convert EUREF89 UTM Zone 33N coordinates to WGS84 lat/lon."""
    a = 6378137.0; f = 1/298.257223563; k0 = 0.9996
    e = math.sqrt(2*f - f*f); e2 = e*e/(1-e*e)
    lon0 = math.radians(15)
    M = y / k0
    mu = M / (a * (1 - e*e/4 - 3*e**4/64 - 5*e**6/256))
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

# --------------------------------------------------------------------------
# PLOTTING HELPERS
# --------------------------------------------------------------------------

VOLTAGE_COLORS = {
    420: '#D32F2F',   # Red
    300: '#2E7D32',   # Green
    145: '#7B1FA2',   # Purple
    132: '#1565C0',   # Blue
    66:  '#5D4037',   # Brown
}
VOLTAGE_WIDTHS = {420: 2.5, 300: 2.0, 145: 1.5, 132: 1.2, 66: 0.8}

# --------------------------------------------------------------------------
# THESIS PLOT STANDARDS — uniform figure sizes and font sizes.
# All topology plots in this file use these constants so the rendered
# thesis figures share consistent typography.
# --------------------------------------------------------------------------
FIGSIZE_FULL_GRID     = (10, 12)   # full-Telemark overview / parallel-offset / change map
FIGSIZE_ZOOM          = (10, 8)    # area-zoom plots (Grenland, Herøya, Gromstul, Vemork)

FONTSIZE_TITLE        = 16
FONTSIZE_AXIS_LABEL   = 13
FONTSIZE_TICK         = 11
FONTSIZE_LEGEND       = 12
FONTSIZE_LEGEND_TITLE = 13
FONTSIZE_KOMMUNE      = 8     # kommune name overlay
FONTSIZE_STATION      = 8     # bus / station name annotation
FONTSIZE_HYDRO        = 7     # hydro plant name + MW annotation


def get_bus_coords(network, buses_df):
    """Build lat/lon lookup for all buses from the buses DataFrame."""
    bus_latlon = {}

    # Internal buses — from buses_df with UTM coordinates
    for _, row in buses_df.iterrows():
        if pd.notna(row.get('x_utm')) and pd.notna(row.get('y_utm')):
            bus_name = row.get('bus_id', row.get('name', ''))
            # Skip EXT buses that were removed during cleanup
            if bus_name.startswith('EXT_') and bus_name not in network.buses.index:
                continue
            lat, lon = utm33_to_latlon(row['x_utm'], row['y_utm'])
            bus_latlon[bus_name] = (lat, lon)

            # Also map voltage sub-buses to same location
            for suffix in ['_420', '_300', '_145', '_132', '_66']:
                sub_name = bus_name + suffix
                if sub_name in network.buses.index:
                    bus_latlon[sub_name] = (lat, lon)

    # Manually added buses — pick up from network.buses if not in buses_df
    for bus in network.buses.index:
        if bus not in bus_latlon:
            x_val = network.buses.loc[bus, 'x']
            y_val = network.buses.loc[bus, 'y']
            if pd.notna(x_val) and pd.notna(y_val) and x_val != 0 and y_val != 0:
                lat, lon = utm33_to_latlon(x_val, y_val)
                bus_latlon[bus] = (lat, lon)

    # External buses — derive from connected line endpoints
    for bus in network.buses.index:
        if bus not in bus_latlon and bus.startswith('EXT_'):
            # Find a line connected to this bus
            connected = network.lines[
                (network.lines.bus0 == bus) | (network.lines.bus1 == bus)]
            if len(connected) > 0:
                line = connected.iloc[0]
                other_bus = line.bus1 if line.bus0 == bus else line.bus0
                if other_bus in bus_latlon:
                    # Place external bus slightly offset from the internal bus
                    lat, lon = bus_latlon[other_bus]
                    bus_latlon[bus] = (lat + 0.02, lon + 0.02)

    # Override manually repositioned EXT buses
    if 'EXT_Skollenborg' in bus_latlon:
        bus_latlon['EXT_Skollenborg'] = (59.61877, 9.66816)
    if 'EXT_Rød' in bus_latlon:
        bus_latlon['EXT_Rød'] = (59.32671, 10.38127)
    if 'EXT_Tveiten' in bus_latlon:
        bus_latlon['EXT_Tveiten'] = (59.32982, 10.38137)

    return bus_latlon


def get_line_voltage(network, line_name):
    """Determine voltage level from line s_nom."""
    s_nom = network.lines.loc[line_name, 's_nom']
    voltage_map = {1500: 420, 1000: 300, 300: 145, 280: 132, 100: 66}
    return voltage_map.get(int(s_nom), 132)


def plot_network_map(network, buses_df, hydro_csv_path, hydro_shp_path,
                     kommune_csv_path, kommune_shp_path,
                     name_suffix="", include_zoom=True):
    """Plot clean network maps using bus-to-bus connections.

    name_suffix: appended before .png on the full-grid figure (e.g. "_future")
    so the same function can plot both current and future grids without
    overwriting it.
    include_zoom: when False, skip the Grenland/Herøya/Gromstul/Vemork zoom
    plots (used for the future grid so the current-grid zooms aren't
    overwritten).
    """

    bus_latlon = get_bus_coords(network, buses_df)

    # --- Load hydro plants ---
    hydro_csv = []
    with open(hydro_csv_path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            try:
                mw = float(row.get('ytelse_MW', 0))
            except ValueError:
                mw = 0
            if row.get('status', '') == 'Drift' and mw > 0:
                hydro_csv.append({'name': row.get('vannkrv', '').strip(), 'mw': mw})
    hydro_geoms = read_shp(hydro_shp_path)
    hydro_pts = []
    for i, attrs in enumerate(hydro_csv):
        if i < len(hydro_geoms) and hydro_geoms[i] is not None:
            lat, lon = utm33_to_latlon(hydro_geoms[i]['x'], hydro_geoms[i]['y'])
            hydro_pts.append({**attrs, 'lat': lat, 'lon': lon})

    # --- Load kommune boundaries ---
    kommune_csv_raw = []
    with open(kommune_csv_path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            kommune_csv_raw.append({
                'name': row.get('kommune', '').strip(),
                'fylke_nr': row.get('fyNr', '').strip()
            })
    kommune_geoms = read_shp(kommune_shp_path)
    kommune_polys = []
    for i, attrs in enumerate(kommune_csv_raw):
        if attrs['fylke_nr'] == '40' and i < len(kommune_geoms) and kommune_geoms[i] is not None:
            lls = [utm33_to_latlon(p[0], p[1]) for p in kommune_geoms[i]['points']]
            kommune_polys.append({
                'name': attrs['name'],
                'lats': [ll[0] for ll in lls],
                'lons': [ll[1] for ll in lls],
            })

    # --- Build line segments from PyPSA network (bus-to-bus) ---
    network_lines = []
    for line_name in network.lines.index:
        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            v = get_line_voltage(network, line_name)
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            is_cable = line_name.endswith('_cable') or '_cable_' in line_name
            network_lines.append({
                'name': line_name, 'voltage': v,
                'lats': [lat0, lat1], 'lons': [lon0, lon1],
                'cable': is_cable,
            })

    # Assign zorder: lower voltage on top so thinner lines aren't hidden
    voltage_zorder = {420: 3, 300: 4, 145: 5, 132: 5, 66: 6}
    for line in network_lines:
        line['zorder'] = voltage_zorder.get(line['voltage'], 5)

    # --- Build transformer links ---
    link_lines = []
    for link_name in network.links.index:
        bus0 = network.links.loc[link_name, 'bus0']
        bus1 = network.links.loc[link_name, 'bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            link_lines.append({
                'name': link_name,
                'lats': [lat0, lat1], 'lons': [lon0, lon1],
            })

    # --- Legend ---
    legend_elements = [
        mlines.Line2D([], [], color=VOLTAGE_COLORS[420], linewidth=2.5, label='420 kV'),
        mlines.Line2D([], [], color=VOLTAGE_COLORS[300], linewidth=2.0, label='300 kV'),
        mlines.Line2D([], [], color=VOLTAGE_COLORS[132], linewidth=1.2, label='132 kV'),
        mlines.Line2D([], [], color=VOLTAGE_COLORS[66], linewidth=0.8, label='66 kV'),
        mlines.Line2D([], [], color='#555555', linewidth=1.2, linestyle='--',
                      label='Underground cable'),
        mlines.Line2D([], [], marker='s', color='w', markerfacecolor='#212121',
                      markersize=5, label='Transformer station'),
        mlines.Line2D([], [], marker='o', color='w', markerfacecolor='#00ACC1',
                      markeredgecolor='#006064', markersize=6, label='Hydro plant'),
        mlines.Line2D([], [], marker='^', color='w', markerfacecolor='#FF5722',
                      markeredgecolor='#CC3D00', markeredgewidth=0.5, markersize=7,
                      label='External grid connection'),
    ]

    # ========================
    # PLOT 1: Full overview
    # ========================
    print("Plotting full network overview...")
    fig, ax = plt.subplots(1, 1, figsize=FIGSIZE_FULL_GRID)
    ax.set_facecolor('#FAFAFA')

    # Kommune boundaries
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#E8E8E8',
                edgecolor='#B0B0B0', linewidth=0.5, zorder=1)
        ax.text(np.mean(km['lons']), np.mean(km['lats']), km['name'],
                fontsize=FONTSIZE_KOMMUNE, ha='center', va='center',
                color='#888888', fontstyle='italic', zorder=2)

    # Network lines (bus-to-bus straight lines)
    for line in network_lines:
        v = line['voltage']
        ax.plot(line['lons'], line['lats'],
                color=VOLTAGE_COLORS.get(v, '#999999'),
                linewidth=VOLTAGE_WIDTHS.get(v, 1.0),
                linestyle='--' if line['cable'] else '-',
                alpha=0.8, zorder=line['zorder'], solid_capstyle='round')

    # Transformer links (dashed grey)
    for link in link_lines:
        ax.plot(link['lons'], link['lats'],
                color='#666666', linewidth=0.8, linestyle='--',
                alpha=0.5, zorder=3)

    # Hydro plants
    for p in hydro_pts:
        size = max(3, min(50, p['mw'] * 0.12))
        ax.scatter(p['lon'], p['lat'], s=size, c='#00ACC1',
                   edgecolors='#006064', linewidths=0.3, alpha=0.7, zorder=4)

    for p in hydro_pts:
        if p['mw'] >= 50:
            ax.annotate(p['name'] + "\n" + str(int(p['mw'])) + " MW",
                        (p['lon'], p['lat']),
                        fontsize=FONTSIZE_HYDRO, fontweight='bold', color='#006064',
                        textcoords='offset points', xytext=(6, 4), zorder=6)

    # Stations (only internal, not EXT_)
    for bus, (lat, lon) in bus_latlon.items():
        if not bus.startswith('EXT_'):
            # Strip voltage suffix for display
            display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
            ax.plot(lon, lat, 's', color='#212121', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)

    # Label major stations
    major_stations = [
        'Rød', 'Porsgrunn', 'Bamble', 'Grenland', 'Tokke', 'Vinje',
        'Songa', 'Kjela', 'Rjukan', 'Vemorktoppen', 'Flatin', 'Hauen',
        'Nordagutu', 'Eidsborg', 'Hjartdøla', 'Einangsmoen',
        'Herøy', 'Herøya_1', 'Herøya_2', 'Herøya_3', 'Herøya_4', 'Knardalstrand', 'Roligheten',
        'Brevik', 'Sørtveit', 'TINNESGATA', 'Gromstul', 'Såheim', 'Frøystul',
        'Hydro_Rjukan_Næringspark', 'Mår', 'Kolltveit', 'Kviteseid', 'Osen', 'Åmdal',
    ]
    labeled = set()
    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            continue
        display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
        if display_name in major_stations and display_name not in labeled:
            labeled.add(display_name)
            ax.annotate(display_name, (lon, lat),
                        fontsize=FONTSIZE_STATION, fontweight='bold',
                        color='#212121',
                        textcoords='offset points', xytext=(5, -6),
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                  edgecolor='none', alpha=0.8), zorder=7)

    # External bus markers (small triangles)
    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3,
                    alpha=0.6, zorder=5)

    ax.legend(handles=legend_elements, loc='lower left',
              fontsize=FONTSIZE_LEGEND,
              framealpha=0.95, edgecolor='#CCCCCC', title='Legend',
              title_fontsize=FONTSIZE_LEGEND_TITLE)
    ax.set_xlabel('Longitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax.set_ylabel('Latitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax.set_title('Telemark Power Grid — Network Topology\n'
                 '420/300 kV transmission + 132/66 kV regional grid',
                 fontsize=FONTSIZE_TITLE, fontweight='bold', pad=12)
    ax.tick_params(labelsize=FONTSIZE_TICK)
    ax.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig(str(BASE_DIR / 'scripts' / f'telemark_grid_map{name_suffix}.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: telemark_grid_map{name_suffix}.png")
    plt.show()

    if not include_zoom:
        return

    # ========================
    # PLOT 2: Grenland zoom
    # ========================
    print("Plotting Grenland area zoom...")
    fig2, ax2 = plt.subplots(1, 1, figsize=FIGSIZE_ZOOM)
    ax2.set_facecolor('#FAFAFA')

    lat_min, lat_max = 59.0, 59.30
    lon_min, lon_max = 9.35, 9.85

    # Kommune boundaries
    for km in kommune_polys:
        ax2.fill(km['lons'], km['lats'], color='#E8E8E8',
                 edgecolor='#B0B0B0', linewidth=0.5, zorder=1)

    # Lines
    for line in network_lines:
        v = line['voltage']
        ax2.plot(line['lons'], line['lats'],
                 color=VOLTAGE_COLORS.get(v, '#999999'),
                 linewidth=VOLTAGE_WIDTHS.get(v, 1.0) * 1.5,
                 linestyle='--' if line['cable'] else '-',
                 alpha=0.8, zorder=line['zorder'], solid_capstyle='round')

    # Transformer links
    for link in link_lines:
        ax2.plot(link['lons'], link['lats'],
                 color='#666666', linewidth=1.0, linestyle='--',
                 alpha=0.5, zorder=3)

    # Hydro in area
    for p in hydro_pts:
        if lat_min <= p['lat'] <= lat_max and lon_min <= p['lon'] <= lon_max:
            size = max(8, min(80, p['mw'] * 0.3))
            ax2.scatter(p['lon'], p['lat'], s=size, c='#00ACC1',
                        edgecolors='#006064', linewidths=0.5, alpha=0.8, zorder=4)
            if p['mw'] >= 5:
                ax2.annotate(p['name'] + " (" + str(int(p['mw'])) + " MW)",
                             (p['lon'], p['lat']),
                             fontsize=FONTSIZE_HYDRO, color='#006064',
                             textcoords='offset points', xytext=(5, 4), zorder=6)

    # All stations in area
    labeled_zoom = set()
    for bus, (lat, lon) in bus_latlon.items():
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            if bus.startswith('EXT_'):
                ax2.plot(lon, lat, '^', color='#FF5722', markersize=6,
                         markeredgecolor='white', markeredgewidth=0.4, zorder=5)
                ax2.annotate(bus.replace('EXT_', '(ext) '), (lon, lat),
                             fontsize=FONTSIZE_STATION, color='#FF5722',
                             textcoords='offset points', xytext=(5, -5),
                             zorder=7)
            else:
                ax2.plot(lon, lat, 's', color='#212121', markersize=6,
                         markeredgecolor='white', markeredgewidth=0.4, zorder=5)
                display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display_name not in labeled_zoom:
                    labeled_zoom.add(display_name)
                    ax2.annotate(display_name, (lon, lat),
                                 fontsize=FONTSIZE_STATION, fontweight='bold',
                                 color='#333333',
                                 textcoords='offset points', xytext=(5, -5),
                                 bbox=dict(boxstyle='round,pad=0.15',
                                           facecolor='white',
                                           edgecolor='#CCCCCC', alpha=0.85),
                                 zorder=7)

    ax2.set_xlim(lon_min, lon_max)
    ax2.set_ylim(lat_min, lat_max)
    ax2.set_xlabel('Longitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax2.set_ylabel('Latitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax2.set_title('Grenland Area — Detailed View\n'
                  'Porsgrunn / Skien / Bamble',
                  fontsize=FONTSIZE_TITLE, fontweight='bold', pad=12)
    ax2.legend(handles=legend_elements, loc='upper right',
               fontsize=FONTSIZE_LEGEND,
               framealpha=0.95, edgecolor='#CCCCCC',
               title='Legend', title_fontsize=FONTSIZE_LEGEND_TITLE)
    ax2.tick_params(labelsize=FONTSIZE_TICK)
    ax2.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig(str(BASE_DIR / 'scripts' / 'telemark_grid_grenland_zoom.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: telemark_grid_grenland_zoom.png")
    plt.show()

    # ========================
    # PLOT 3: Herøya zoom
    # ========================
    print("Plotting Herøya area zoom...")
    fig3, ax3 = plt.subplots(1, 1, figsize=FIGSIZE_ZOOM)
    ax3.set_facecolor('#FAFAFA')

    # Tight bounds around Herøya area buses
    lat_min_h, lat_max_h = 59.113, 59.130
    lon_min_h, lon_max_h = 9.60, 9.65

    # Kommune boundaries
    for km in kommune_polys:
        ax3.fill(km['lons'], km['lats'], color='#E8E8E8',
                 edgecolor='#B0B0B0', linewidth=0.5, zorder=1)

    # Lines in area
    for line in network_lines:
        v = line['voltage']
        ax3.plot(line['lons'], line['lats'],
                 color=VOLTAGE_COLORS.get(v, '#999999'),
                 linewidth=VOLTAGE_WIDTHS.get(v, 1.0) * 2.5,
                 linestyle='--' if line['cable'] else '-',
                 alpha=0.85, zorder=line['zorder'], solid_capstyle='round')

    # Transformer links
    for link in link_lines:
        ax3.plot(link['lons'], link['lats'],
                 color='#666666', linewidth=1.5, linestyle='--',
                 alpha=0.5, zorder=3)

    # Line labels along cables
    heroya_cables = [
        'Knardalstrand_Heroya2_line_1', 'Knardalstrand_Heroya2_line_2',
        'Knardalstrand_Heroya2_line_3', 'Knardalstrand_Heroya2_line_4',
        'Knardalstrand_Roligheten_cable', 'Roligheten_Heroya4_cable',
        'Knardalstrand_Heroya1_cable',
        'Heroy_Heroya3_cable', 'Heroy_Heroya3_132_cable',
        'Heroya3_Heroya1_cable',
        'Heroya3_Heroya4_cable_1', 'Heroya3_Heroya4_cable_2',
    ]
    for line in network_lines:
        if line['name'] in heroya_cables:
            mid_lat = np.mean(line['lats'])
            mid_lon = np.mean(line['lons'])
            # Short display name
            display = line['name'].replace('_cable_1', ' (1)').replace(
                '_cable_2', ' (2)').replace('_cable', '')
            ax3.annotate(display, (mid_lon, mid_lat),
                         fontsize=5.5, color='#555555', fontstyle='italic',
                         textcoords='offset points', xytext=(4, 3),
                         zorder=8)

    # Hydro in area
    for p in hydro_pts:
        if lat_min_h <= p['lat'] <= lat_max_h and lon_min_h <= p['lon'] <= lon_max_h:
            size = max(12, min(100, p['mw'] * 0.5))
            ax3.scatter(p['lon'], p['lat'], s=size, c='#00ACC1',
                        edgecolors='#006064', linewidths=0.5, alpha=0.8, zorder=4)
            ax3.annotate(p['name'] + " (" + str(int(p['mw'])) + " MW)",
                         (p['lon'], p['lat']),
                         fontsize=FONTSIZE_HYDRO, color='#006064',
                         textcoords='offset points', xytext=(5, 4), zorder=6)

    # All stations in area — label everything
    labeled_heroya = set()
    for bus, (lat, lon) in bus_latlon.items():
        if lat_min_h <= lat <= lat_max_h and lon_min_h <= lon <= lon_max_h:
            if bus.startswith('EXT_'):
                ax3.plot(lon, lat, '^', color='#FF5722', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                ax3.annotate(bus.replace('EXT_', '(ext) '), (lon, lat),
                             fontsize=FONTSIZE_STATION, color='#FF5722',
                             textcoords='offset points', xytext=(6, -6),
                             zorder=7)
            else:
                ax3.plot(lon, lat, 's', color='#212121', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display_name not in labeled_heroya:
                    labeled_heroya.add(display_name)
                    ax3.annotate(display_name, (lon, lat),
                                 fontsize=FONTSIZE_STATION, fontweight='bold',
                                 color='#212121',
                                 textcoords='offset points', xytext=(7, -7),
                                 bbox=dict(boxstyle='round,pad=0.2',
                                           facecolor='white',
                                           edgecolor='#AAAAAA', alpha=0.9),
                                 zorder=7)

    ax3.set_xlim(lon_min_h, lon_max_h)
    ax3.set_ylim(lat_min_h, lat_max_h)
    ax3.set_xlabel('Longitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax3.set_ylabel('Latitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax3.set_title('Herøya Area — Topology Detail\n'
                  'Knardalstrand / Roligheten / Herøya 1 / Herøya 2a,2b / Herøya 3 / Herøy',
                  fontsize=FONTSIZE_TITLE, fontweight='bold', pad=12)
    ax3.legend(handles=legend_elements, loc='lower left',
               fontsize=FONTSIZE_LEGEND,
               framealpha=0.95, edgecolor='#CCCCCC',
               title='Legend', title_fontsize=FONTSIZE_LEGEND_TITLE)
    ax3.tick_params(labelsize=FONTSIZE_TICK)
    ax3.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig(str(BASE_DIR / 'scripts' / 'telemark_grid_heroya_zoom.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: telemark_grid_heroya_zoom.png")
    plt.show()

    # ========================
    # PLOT 4: Gromstul/Rød zoom
    # ========================
    print("Plotting Gromstul/Rød area zoom...")
    fig4, ax4 = plt.subplots(1, 1, figsize=FIGSIZE_ZOOM)
    ax4.set_facecolor('#FAFAFA')

    # Bounds around Gromstul and Rød area
    lat_min_g, lat_max_g = 59.24, 59.30
    lon_min_g, lon_max_g = 9.48, 9.60

    # Kommune boundaries
    for km in kommune_polys:
        ax4.fill(km['lons'], km['lats'], color='#E8E8E8',
                 edgecolor='#B0B0B0', linewidth=0.5, zorder=1)

    # Lines in area
    for line in network_lines:
        v = line['voltage']
        ax4.plot(line['lons'], line['lats'],
                 color=VOLTAGE_COLORS.get(v, '#999999'),
                 linewidth=VOLTAGE_WIDTHS.get(v, 1.0) * 2.5,
                 linestyle='--' if line['cable'] else '-',
                 alpha=0.85, zorder=line['zorder'], solid_capstyle='round')

    # Transformer links
    for link in link_lines:
        ax4.plot(link['lons'], link['lats'],
                 color='#666666', linewidth=1.5, linestyle='--',
                 alpha=0.5, zorder=3)

    # Hydro in area
    for p in hydro_pts:
        if lat_min_g <= p['lat'] <= lat_max_g and lon_min_g <= p['lon'] <= lon_max_g:
            size = max(12, min(100, p['mw'] * 0.5))
            ax4.scatter(p['lon'], p['lat'], s=size, c='#00ACC1',
                        edgecolors='#006064', linewidths=0.5, alpha=0.8, zorder=4)
            ax4.annotate(p['name'] + " (" + str(int(p['mw'])) + " MW)",
                         (p['lon'], p['lat']),
                         fontsize=FONTSIZE_HYDRO, color='#006064',
                         textcoords='offset points', xytext=(5, 4), zorder=6)

    # All stations in area — label everything
    labeled_gromstul = set()
    for bus, (lat, lon) in bus_latlon.items():
        if lat_min_g <= lat <= lat_max_g and lon_min_g <= lon <= lon_max_g:
            if bus.startswith('EXT_'):
                ax4.plot(lon, lat, '^', color='#FF5722', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                ax4.annotate(bus.replace('EXT_', '(ext) '), (lon, lat),
                             fontsize=FONTSIZE_STATION, color='#FF5722',
                             textcoords='offset points', xytext=(6, -6),
                             zorder=7)
            else:
                ax4.plot(lon, lat, 's', color='#212121', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display_name not in labeled_gromstul:
                    labeled_gromstul.add(display_name)
                    ax4.annotate(display_name, (lon, lat),
                                 fontsize=FONTSIZE_STATION, fontweight='bold',
                                 color='#212121',
                                 textcoords='offset points', xytext=(7, -7),
                                 bbox=dict(boxstyle='round,pad=0.2',
                                           facecolor='white',
                                           edgecolor='#AAAAAA', alpha=0.9),
                                 zorder=7)

    ax4.set_xlim(lon_min_g, lon_max_g)
    ax4.set_ylim(lat_min_g, lat_max_g)
    ax4.set_xlabel('Longitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax4.set_ylabel('Latitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax4.set_title('Gromstul / Rød Area — Detail View\n'
                  'Gromstul koblingsstasjon and Rød transformer station',
                  fontsize=FONTSIZE_TITLE, fontweight='bold', pad=12)
    ax4.legend(handles=legend_elements, loc='upper left',
               fontsize=FONTSIZE_LEGEND,
               framealpha=0.95, edgecolor='#CCCCCC',
               title='Legend', title_fontsize=FONTSIZE_LEGEND_TITLE)
    ax4.tick_params(labelsize=FONTSIZE_TICK)
    ax4.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig(str(BASE_DIR / 'scripts' / 'telemark_grid_gromstul_zoom.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: telemark_grid_gromstul_zoom.png")
    plt.show()

    # ========================
    # PLOT 5: Vemorktoppen/Rjukan zoom
    # ========================
    print("Plotting Vemorktoppen/Rjukan area zoom...")
    fig5, ax5 = plt.subplots(1, 1, figsize=FIGSIZE_ZOOM)
    ax5.set_facecolor('#FAFAFA')

    lat_min_v, lat_max_v = 59.81, 59.91
    lon_min_v, lon_max_v = 8.30, 8.75

    # Kommune boundaries
    for km in kommune_polys:
        ax5.fill(km['lons'], km['lats'], color='#E8E8E8',
                 edgecolor='#B0B0B0', linewidth=0.5, zorder=1)

    # Lines in area
    for line in network_lines:
        v = line['voltage']
        ax5.plot(line['lons'], line['lats'],
                 color=VOLTAGE_COLORS.get(v, '#999999'),
                 linewidth=VOLTAGE_WIDTHS.get(v, 1.0) * 2.5,
                 linestyle='--' if line['cable'] else '-',
                 alpha=0.85, zorder=line['zorder'], solid_capstyle='round')

    # Transformer links
    for link in link_lines:
        ax5.plot(link['lons'], link['lats'],
                 color='#666666', linewidth=1.5, linestyle='--',
                 alpha=0.5, zorder=3)

    # Hydro in area
    for p in hydro_pts:
        if lat_min_v <= p['lat'] <= lat_max_v and lon_min_v <= p['lon'] <= lon_max_v:
            size = max(12, min(100, p['mw'] * 0.5))
            ax5.scatter(p['lon'], p['lat'], s=size, c='#00ACC1',
                        edgecolors='#006064', linewidths=0.5, alpha=0.8, zorder=4)
            ax5.annotate(p['name'] + " (" + str(int(p['mw'])) + " MW)",
                         (p['lon'], p['lat']),
                         fontsize=FONTSIZE_HYDRO, color='#006064',
                         textcoords='offset points', xytext=(5, 4), zorder=6)

    # All stations in area
    labeled_vemork = set()
    for bus, (lat, lon) in bus_latlon.items():
        if lat_min_v <= lat <= lat_max_v and lon_min_v <= lon <= lon_max_v:
            if bus.startswith('EXT_'):
                ax5.plot(lon, lat, '^', color='#FF5722', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                ax5.annotate(bus.replace('EXT_', '(ext) '), (lon, lat),
                             fontsize=FONTSIZE_STATION, color='#FF5722',
                             textcoords='offset points', xytext=(6, -6),
                             zorder=7)
            else:
                ax5.plot(lon, lat, 's', color='#212121', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display_name not in labeled_vemork:
                    labeled_vemork.add(display_name)
                    ax5.annotate(display_name, (lon, lat),
                                 fontsize=FONTSIZE_STATION, fontweight='bold',
                                 color='#212121',
                                 textcoords='offset points', xytext=(7, -7),
                                 bbox=dict(boxstyle='round,pad=0.2',
                                           facecolor='white',
                                           edgecolor='#AAAAAA', alpha=0.9),
                                 zorder=7)

    ax5.set_xlim(lon_min_v, lon_max_v)
    ax5.set_ylim(lat_min_v, lat_max_v)
    ax5.set_xlabel('Longitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax5.set_ylabel('Latitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax5.set_title('Vemorktoppen / Rjukan Area — Detail View\n'
                  'Vemorktoppen switching station and Rjukan transformer station',
                  fontsize=FONTSIZE_TITLE, fontweight='bold', pad=12)
    ax5.legend(handles=legend_elements, loc='upper left',
               fontsize=FONTSIZE_LEGEND,
               framealpha=0.95, edgecolor='#CCCCCC',
               title='Legend', title_fontsize=FONTSIZE_LEGEND_TITLE)
    ax5.tick_params(labelsize=FONTSIZE_TICK)
    ax5.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig(str(BASE_DIR / 'scripts' / 'telemark_grid_vemork_zoom.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: telemark_grid_vemork_zoom.png")
    plt.show()


# --------------------------------------------------------------------------
# GRID CHANGE MAP (current → future)
# --------------------------------------------------------------------------

def _load_kommune_polys(kommune_csv_path, kommune_shp_path):
    """Load Telemark (fylke 40) kommune polygons. Returns list of dicts with
    'name', 'lats', 'lons'."""
    kommune_csv_raw = []
    with open(kommune_csv_path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            kommune_csv_raw.append({
                'name': row.get('kommune', '').strip(),
                'fylke_nr': row.get('fyNr', '').strip(),
            })
    kommune_geoms = read_shp(kommune_shp_path)
    polys = []
    for i, attrs in enumerate(kommune_csv_raw):
        if attrs['fylke_nr'] == '40' and i < len(kommune_geoms) and kommune_geoms[i] is not None:
            lls = [utm33_to_latlon(p[0], p[1]) for p in kommune_geoms[i]['points']]
            polys.append({
                'name': attrs['name'],
                'lats': [ll[0] for ll in lls],
                'lons': [ll[1] for ll in lls],
            })
    return polys


def plot_parallel_offset_map(network, buses_df, kommune_polys,
                             output_path, grid_label):
    """Topology plot where parallel lines (same bus pair) are offset
    perpendicular to their axis so each individual line is visible.
    No bus name labels, no power-plant markers."""
    from collections import defaultdict
    print(f"Plotting parallel-offset topology — {grid_label} grid...")

    bus_latlon = get_bus_coords(network, buses_df)

    # Group lines by canonical (bus0, bus1) so reversed pairs collapse.
    line_groups = defaultdict(list)
    for line_name in network.lines.index:
        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']
        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue
        key = tuple(sorted((bus0, bus1)))
        line_groups[key].append(line_name)

    # Offset step in degrees longitude (≈ 200 m at this latitude).
    OFFSET_DEG = 0.0035

    fig, ax = plt.subplots(1, 1, figsize=FIGSIZE_FULL_GRID)
    ax.set_facecolor('#FAFAFA')

    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#E8E8E8',
                edgecolor='#B0B0B0', linewidth=0.5, zorder=1)
        ax.text(np.mean(km['lons']), np.mean(km['lats']), km['name'],
                fontsize=FONTSIZE_KOMMUNE, ha='center', va='center',
                color='#888888', fontstyle='italic', zorder=2)

    for (bus_a, bus_b), lines in line_groups.items():
        lat_a, lon_a = bus_latlon[bus_a]
        lat_b, lon_b = bus_latlon[bus_b]
        dlat = lat_b - lat_a
        dlon = lon_b - lon_a
        seg = math.hypot(dlat, dlon)
        if seg < 1e-9:
            continue
        # Perpendicular unit vector to the segment
        perp_lon = -dlat / seg
        perp_lat = dlon / seg
        n = len(lines)
        for i, line_name in enumerate(lines):
            offset = (i - (n - 1) / 2.0) * OFFSET_DEG
            o_lon = perp_lon * offset
            o_lat = perp_lat * offset
            v = get_line_voltage(network, line_name)
            is_cable = line_name.endswith('_cable') or '_cable_' in line_name
            ax.plot([lon_a + o_lon, lon_b + o_lon],
                    [lat_a + o_lat, lat_b + o_lat],
                    color=VOLTAGE_COLORS.get(v, '#999999'),
                    linewidth=VOLTAGE_WIDTHS.get(v, 1.0),
                    linestyle='--' if is_cable else '-',
                    alpha=0.85, zorder=4 + i, solid_capstyle='round')

    # Transformer links (in place, no offset — they're co-located by definition)
    for link_name in network.links.index:
        bus0 = network.links.loc[link_name, 'bus0']
        bus1 = network.links.loc[link_name, 'bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#666666',
                    linewidth=0.6, linestyle=':', alpha=0.4, zorder=3)

    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3,
                    alpha=0.7, zorder=5)
        else:
            ax.plot(lon, lat, 's', color='#212121', markersize=3,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)

    legend_elements = [
        mlines.Line2D([], [], color=VOLTAGE_COLORS[420], linewidth=2.5, label='420 kV'),
        mlines.Line2D([], [], color=VOLTAGE_COLORS[300], linewidth=2.0, label='300 kV'),
        mlines.Line2D([], [], color=VOLTAGE_COLORS[132], linewidth=1.2, label='132 kV'),
        mlines.Line2D([], [], color=VOLTAGE_COLORS[66], linewidth=0.8, label='66 kV'),
        mlines.Line2D([], [], color='#555555', linewidth=1.2, linestyle='--',
                      label='Underground cable'),
        mlines.Line2D([], [], marker='s', color='w', markerfacecolor='#212121',
                      markersize=5, label='Substation'),
        mlines.Line2D([], [], marker='^', color='w', markerfacecolor='#FF5722',
                      markersize=7, label='External grid'),
    ]
    ax.legend(handles=legend_elements, loc='lower left',
              fontsize=FONTSIZE_LEGEND,
              framealpha=0.95, edgecolor='#CCCCCC', title='Legend',
              title_fontsize=FONTSIZE_LEGEND_TITLE)

    ax.set_xlabel('Longitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax.set_ylabel('Latitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax.set_title(f'Telemark Power Grid — Network topology '
                 f'({grid_label} grid)',
                 fontsize=FONTSIZE_TITLE, fontweight='bold', pad=12)
    ax.tick_params(labelsize=FONTSIZE_TICK)
    ax.set_aspect(1.8)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path.relative_to(BASE_DIR)}")


def plot_grid_change_map(current_network, future_network, buses_df,
                         kommune_csv_path, kommune_shp_path, output_path):
    """Map of the future network with new/upgraded lines and new buses
    highlighted relative to the current network. A line is "changed" if it
    is in the future grid but not the current one, or if its s_nom differs.
    """
    print("Plotting grid change map (current → future)...")
    bus_latlon = get_bus_coords(future_network, buses_df)

    cur_lines = current_network.lines
    fut_lines = future_network.lines
    changed_lines = set()
    for line in fut_lines.index:
        if line not in cur_lines.index:
            changed_lines.add(line)
        elif fut_lines.loc[line, 's_nom'] != cur_lines.loc[line, 's_nom']:
            changed_lines.add(line)

    new_buses = set(future_network.buses.index) - set(current_network.buses.index)

    kommune_csv_raw = []
    with open(kommune_csv_path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            kommune_csv_raw.append({
                'name': row.get('kommune', '').strip(),
                'fylke_nr': row.get('fyNr', '').strip()
            })
    kommune_geoms = read_shp(kommune_shp_path)
    kommune_polys = []
    for i, attrs in enumerate(kommune_csv_raw):
        if attrs['fylke_nr'] == '40' and i < len(kommune_geoms) and kommune_geoms[i] is not None:
            lls = [utm33_to_latlon(p[0], p[1]) for p in kommune_geoms[i]['points']]
            kommune_polys.append({
                'name': attrs['name'],
                'lats': [ll[0] for ll in lls],
                'lons': [ll[1] for ll in lls],
            })

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL_GRID)
    ax.set_facecolor('#F5F5F5')

    mean_lat = np.mean([lat for lat, lon in bus_latlon.values()])
    lon_correction = np.cos(np.deg2rad(mean_lat))
    if lon_correction <= 0 or np.isnan(lon_correction):
        lon_correction = np.cos(np.deg2rad(59.5))
    ax.set_aspect(1.0 / lon_correction)

    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#EEEEEE',
                edgecolor='#BDBDBD', linewidth=0.5, zorder=1)
        ax.text(np.mean(km['lons']), np.mean(km['lats']), km['name'],
                fontsize=FONTSIZE_KOMMUNE, ha='center', va='center',
                color='#999999', fontstyle='italic', zorder=2)

    for line in fut_lines.index:
        bus0 = fut_lines.loc[line, 'bus0']
        bus1 = fut_lines.loc[line, 'bus1']
        if bus0 not in bus_latlon or bus1 not in bus_latlon:
            continue
        lat0, lon0 = bus_latlon[bus0]
        lat1, lon1 = bus_latlon[bus1]
        v = get_line_voltage(future_network, line)
        base_width = VOLTAGE_WIDTHS.get(v, 1.0)

        if line in changed_lines:
            color, width, alpha, zorder = '#2E7D32', base_width * 1.7, 0.95, 4
        else:
            color, width, alpha, zorder = '#212121', base_width, 0.6, 3

        ax.plot([lon0, lon1], [lat0, lat1], color=color,
                linewidth=width, alpha=alpha, zorder=zorder,
                solid_capstyle='round')

    for link in future_network.links.index:
        bus0 = future_network.links.loc[link, 'bus0']
        bus1 = future_network.links.loc[link, 'bus1']
        if bus0 in bus_latlon and bus1 in bus_latlon:
            lat0, lon0 = bus_latlon[bus0]
            lat1, lon1 = bus_latlon[bus1]
            ax.plot([lon0, lon1], [lat0, lat1], color='#9E9E9E',
                    linewidth=0.4, linestyle='--', alpha=0.3, zorder=2)

    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=3,
                    markeredgecolor='white', markeredgewidth=0.2,
                    alpha=0.5, zorder=5)
        elif bus in new_buses:
            ax.plot(lon, lat, 's', color='#1565C0', markersize=3.5,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=6)
        else:
            ax.plot(lon, lat, 's', color='#212121', markersize=3.5,
                    markeredgecolor='white', markeredgewidth=0.3, zorder=5)

    legend_elements = [
        mlines.Line2D([], [], color='#212121', lw=1.5, alpha=0.6,
                      label='Existing line'),
        mlines.Line2D([], [], color='#2E7D32', lw=2.5,
                      label='New or upgraded line'),
        mlines.Line2D([], [], marker='s', color='w',
                      markerfacecolor='#1565C0', markersize=6,
                      markeredgecolor='white', markeredgewidth=0.3,
                      lw=0, label='New bus'),
    ]
    ax.legend(handles=legend_elements, loc='lower left',
              fontsize=FONTSIZE_LEGEND,
              framealpha=0.95, edgecolor='#CCCCCC',
              title='Legend', title_fontsize=FONTSIZE_LEGEND_TITLE)

    ax.set_title('Grid changes — current → future',
                 fontsize=FONTSIZE_TITLE, fontweight='bold', pad=10)
    ax.set_xlabel('Longitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax.set_ylabel('Latitude', fontsize=FONTSIZE_AXIS_LABEL)
    ax.tick_params(labelsize=FONTSIZE_TICK)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  changed lines: {len(changed_lines)} of {len(fut_lines)}")
    print(f"  new buses: {len(new_buses)}")
    print(f"  Saved: {output_path.relative_to(BASE_DIR)}")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading exported network from telemark_pypsa_export/...")
    network = pypsa.Network()
    network.import_from_csv_folder(str(NETWORK_DIR))
    print(f"  {len(network.buses)} buses, {len(network.lines)} lines, "
          f"{len(network.links)} links, {len(network.generators)} generators")

    buses_df = pd.read_csv(NETWORK_DIR / "bus_metadata.csv")
    print(f"  {len(buses_df)} bus metadata entries")

    plot_network_map(network, buses_df, HYDRO_CSV, HYDRO_SHP, KOMMUNE_CSV, KOMMUNE_SHP)

    # --- Future grid (Statnett planned upgrades) ---
    if FUTURE_NETWORK_DIR.exists():
        print("\nLoading future grid from telemark_loaded_network_future/...")
        future_network = pypsa.Network()
        future_network.import_from_csv_folder(str(FUTURE_NETWORK_DIR))
        print(f"  {len(future_network.buses)} buses, {len(future_network.lines)} lines, "
              f"{len(future_network.links)} links, "
              f"{len(future_network.generators)} generators")
        plot_network_map(future_network, buses_df, HYDRO_CSV, HYDRO_SHP,
                         KOMMUNE_CSV, KOMMUNE_SHP,
                         name_suffix="_future", include_zoom=False)

        plot_grid_change_map(
            network, future_network, buses_df,
            KOMMUNE_CSV, KOMMUNE_SHP,
            output_path=BASE_DIR / "scripts" / "telemark_grid_change_map.png",
        )
    else:
        print(f"\nSkipping future grid plot — {FUTURE_NETWORK_DIR} not found. "
              f"Run TelemarkStatnettFutureGrid.py first.")

    # ----------------------------------------------------------------------
    # Parallel-line-offset topology (current + future) — output to scripts/
    # ----------------------------------------------------------------------
    kommune_polys_shared = _load_kommune_polys(KOMMUNE_CSV, KOMMUNE_SHP)

    plot_parallel_offset_map(
        network, buses_df, kommune_polys_shared,
        output_path=BASE_DIR / "scripts" / "telemark_grid_parallel_offset.png",
        grid_label="current",
    )

    if FUTURE_NETWORK_DIR.exists():
        plot_parallel_offset_map(
            future_network, buses_df, kommune_polys_shared,
            output_path=BASE_DIR / "scripts" / "telemark_grid_parallel_offset_future.png",
            grid_label="future",
        )
