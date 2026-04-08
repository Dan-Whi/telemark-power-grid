# -*- coding: utf-8 -*-
"""
Telemark Power Grid - PyPSA Network Topology
=============================================
Master Thesis Project

Build and inspect the network topology.
- Buses from transformer stations
- Lines from transmission (420/300 kV) and regional (132/66 kV) grids
- Transformers connecting voltage levels at multi-voltage stations
- Hydro and solar generators
- External grid connections / power exchange

Coordinate system: EUREF89 UTM Zone 33 (EPSG:25833)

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
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

warnings.filterwarnings('ignore')

# --------------------------------------------------------------------------
### CONFIGURATION
# --------------------------------------------------------------------------

DATA_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model" / "data"

TRANSFORMER_CSV = DATA_DIR / "Transformatorstasjoner.csv"
TRANSMISSION_CSV = DATA_DIR / "Transmisjonsnett luftledning.csv"
REGIONAL_CSV = DATA_DIR / "Regionalnett luftledning.csv"
HYDRO_CSV = DATA_DIR / "Vannkraftverk.csv"
SOLAR_CSV = DATA_DIR / "Solkraft_konsesjonsbehandling.csv"
KOMMUNE_CSV = DATA_DIR / "Kommunegrense_N250.csv"

TRANSMISSION_SHP = DATA_DIR / "Transmisjonsnett luftledning.shp"
REGIONAL_SHP = DATA_DIR / "Regionalnett luftledning.shp"
KOMMUNE_SHP = DATA_DIR / "Kommunegrense_N250.shp"
HYDRO_SHP = DATA_DIR / "Vannkraftverk.shp"
SOLAR_SHP = DATA_DIR / "Solkraft_konsesjonsbehandling.shp"

# Maximum distance (meters) to snap a line endpoint to a bus
MAX_SNAP_DISTANCE = 5000

# Include solar plants by status
INCLUDE_SOLAR_PLANNED = False
INCLUDE_SOLAR_APPROVED = True

# Line parameters per voltage level (per km)
# 37 38
# 18/481 
# 035 ohm/km duplex linjer
LINE_PARAMS = {
    420: {"r_per_km": 0.028, "x_per_km": 0.270, "s_nom": 1500},
    300: {"r_per_km": 0.035, "x_per_km": 0.290, "s_nom": 1000},
    145: {"r_per_km": 0.060, "x_per_km": 0.330, "s_nom": 300},
    132: {"r_per_km": 0.067, "x_per_km": 0.340, "s_nom": 280},
    66:  {"r_per_km": 0.120, "x_per_km": 0.380, "s_nom": 100},
}

#3000A 420kv
#1500A 300kV

# Transformer link capacities between voltage levels (MVA)MVA
# 420 1000 MVA
TRANSFORMER_CAPACITY = {
    (420, 300): 1000,
    (420, 132): 400,
    (300, 132): 400,
    (300, 66):  200,
    (132, 66):  200,
}

# --------------------------------------------------------------------------
# HARDCODED CLEANUP SETTINGS
# --------------------------------------------------------------------------

# Raw merged line rows to remove from all_lines after endpoint matching
BAD_ALL_LINE_INDICES = [33, 42, 98, 100, 101, 104, 105]

# Empty isolated buses that can be removed directly
SAFE_REMOVE_BUSES = [
    # Original bad / isolated buses
    'AAMDAL',
    'Drangedal',
    'KOLLTVEIT',
    'Lio',
    'Mo_Telemark_11_kV',
    'NESLANDSVATN_TRANSFORMATORSTASJON',
    'NORDAGUTU_TRANSFORMATORSTASJON',
    'SANDVIKSKOLLEN',
    'SELJORD_TRAFOSTASJON',
    'Sam_Eyde_132_kV',
    'T1_ÅMDAL',
    'Tudal',
    'UNNAMED',
    'EXT_LINE101_start',
    'EXT_LINE42_end',

    # Remaining disconnected islands
    'EXT_Hjartdøla',
    'EXT_Rød_del_2h',
    'EXT_Rød_del_2v',
    'MÆL',
    'Mår',
    'KVITESEID_TRAFOSTASJON',
    'T1_OSEN',
    'EXT_Dolven',
    'EXT_Solum',
    
    # Roligheten 145kV is incorrect — actual voltage is 132 kV (OpenInfraMap)
    'Roligheten_145',

    # Sørtveit is 132 kV only — the 420/300 kV buses are incorrect (OpenInfraMap)
    'Sørtveit_420',
    'Sørtveit_300',

    # Vemorktoppen is 300 kV only — no 420 kV bus (OpenInfraMap)
    'Vemorktoppen_420',

    # Radial ext buses removal
    "EXT_BRÅTEN",
    "EXT_S_66_T_BRÅTEN",
    "EXT_DALSFOS_AVGR_MAST215",
    "EXT_Meen",
    "EXT_Årlifoss",
    # "EXT_Skollenborg",  # now used: Tinnesgata-Skollenborg 132 kV line
    "EXT_Grønvollfoss_1_2",
    "EXT_Frøystul",
    "EXT_Ålamoen",
    "EXT_Svelgfoss",
    "EXT_Grønvollfoss",
    "EXT_Gjerdemyra",
    
]

# Buses that should not survive as final buses, but whose generation
# must first be remapped to connected buses
BUS_REMAP = {
    'Lio': 'LIO_66',
    'Mo_Telemark_11_kV': 'Rød_132',
    'Tudal': 'Opdalen',
    'KOLLTVEIT': 'Flatin',
    'T1_ÅMDAL': 'Flatin',
    'SANDVIKSKOLLEN': 'Tørdal',
    'EXT_LINE101_start': 'SKRIMSDALEN',
}

# Hydro generators currently landing on UNNAMED should be remapped explicitly
HYDRO_REMAP = {
    # Previously remapped hydro from bad isolated buses
    'HYDRO_Berlifoss': 'SKRIMSDALEN',
    'HYDRO_Høgefoss': 'SKRIMSDALEN',
    'HYDRO_Tjønnefoss': 'SKRIMSDALEN',
    'HYDRO_Nisserdam': 'SKRIMSDALEN',
    'HYDRO_Skogbuåna': 'SKRIMSDALEN',
    'HYDRO_Høgefoss_Nissedal': 'SKRIMSDALEN',
    'HYDRO_Åmotsfoss': 'SKRIMSDALEN',

    # MÆL–Mår island -> main system
    'HYDRO_Mæl': 'Rjukan_132',
    'HYDRO_Tinnkraft': 'Rjukan_132',
    'HYDRO_Middøla': 'Rjukan_132',
    'HYDRO_Nedre Urdalen': 'Rjukan_132',
    'HYDRO_Husvollåe': 'Rjukan_132',
    'HYDRO_Mår': 'Rjukan_132',
    'HYDRO_Kvitåi': 'Rjukan_132',

    # KVITESEID_TRAFOSTASJON–T1_OSEN island -> main system
    'HYDRO_Åmdal': 'Flatin',
    'HYDRO_Osen': 'Flatin',
    'HYDRO_Skree': 'Flatin',
    'HYDRO_Flatlandsåi': 'Flatin',
    'HYDRO_Heiåi': 'Flatin',
    'HYDRO_Mærdalsåi': 'Flatin',
    'HYDRO_Heggtveit': 'Flatin',
    'HYDRO_Bergesåi': 'Flatin',
}


# --------------------------------------------------------------------------
# SHAPEFILE PARSER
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
# DATA LOADING
# --------------------------------------------------------------------------

def parse_utm_geometry(geom_str):
    """Parse 'X: 191689.37, Y: 6561676.35, Z: NaN' into (x, y)."""
    match = re.search(r'X:\s*([\d.]+),\s*Y:\s*([\d.]+)', geom_str)
    if match:
        return float(match.group(1)), float(match.group(2))
    return None, None


def load_transformer_stations(csv_path):
    """Load transformer stations from CSV."""
    rows = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            x, y = parse_utm_geometry(row['geometry'])
            if x is not None:
                rows.append({
                    'name': row['Navn'].strip(),
                    'owner': row.get('Eier', '').strip(),
                    'x_utm': x,
                    'y_utm': y,
                    'nve_id': row.get('nveNetbasID', ''),
                    'year': row.get('driftsattaar', ''),
                })
    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)} transformer stations")
    return df


def load_lines_with_geometry(csv_path, shp_path):
    """Load line data from CSV and geometry from .shp (matched by index)."""
    csv_rows = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            voltage = row.get('spenning_kV', '').strip()
            try:
                voltage = int(voltage)
            except ValueError:
                voltage = 0
            csv_rows.append({
                'name': row.get('navn', '').strip(),
                'voltage_kv': voltage,
                'length_m': float(row.get('Shape.STLength()', 0)),
                'owner': row.get('Eier', '').strip(),
                'year': row.get('driftsattaar', ''),
            })

    geometries = read_shp(shp_path)

    for i, attrs in enumerate(csv_rows):
        if i < len(geometries) and geometries[i] is not None:
            pts = geometries[i]['points']
            attrs['start_x'] = pts[0][0]
            attrs['start_y'] = pts[0][1]
            attrs['end_x'] = pts[-1][0]
            attrs['end_y'] = pts[-1][1]
            attrs['geometry_points'] = pts
        else:
            attrs['start_x'] = None
            attrs['start_y'] = None
            attrs['end_x'] = None
            attrs['end_y'] = None
            attrs['geometry_points'] = []

    df = pd.DataFrame(csv_rows)
    print(f"  Loaded {len(df)} lines "
          f"(voltages: {sorted(df['voltage_kv'].unique())})")
    return df


def load_hydro_plants(csv_path, shp_path):
    """Load operational hydro power plants."""
    csv_rows = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mw = float(row.get('ytelse_MW', 0))
            except ValueError:
                mw = 0
            try:
                gwh = float(row.get('energiekv', 0))
            except ValueError:
                gwh = 0
            csv_rows.append({
                'name': row.get('vannkrv', '').strip(),
                'type': row.get('vannkrvTyp', '').strip(),
                'status': row.get('status', '').strip(),
                'capacity_mw': mw,
                'energy_gwh': gwh,
                'kommune_nr': row.get('kommuneNr', ''),
                'kommune': row.get('kommNavn', '').strip(),
            })

    geometries = read_shp(shp_path)
    for i, attrs in enumerate(csv_rows):
        if i < len(geometries) and geometries[i] is not None:
            attrs['x_utm'] = geometries[i]['x']
            attrs['y_utm'] = geometries[i]['y']
        else:
            attrs['x_utm'] = None
            attrs['y_utm'] = None

    #df = pd.DataFrame(csv_rows)
    #df = df[df['status'] == 'Drift'].copy()
    
    df = pd.DataFrame(csv_rows)
    df['capacity_mw'] = pd.to_numeric(df['capacity_mw'], errors='coerce')

    df = df[df['status'] == 'Drift'].copy()

    n_bad = (df['capacity_mw'] <= 0).sum()
    if n_bad > 0:
        print(f"  Removing {n_bad} hydro plants with nonpositive capacity")

    df = df[df['capacity_mw'] > 0].copy()
    
    print(f"  Loaded {len(df)} operational hydro plants "
          f"(total: {df['capacity_mw'].sum():.0f} MW)")
    return df


def load_solar_plants(csv_path, shp_path,
                      include_planned=False, include_approved=True):
    """Load solar power plants."""
    csv_rows = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mw = float(row.get('effekt_MW', 0) or 0)
            except ValueError:
                mw = 0
            csv_rows.append({
                'name': row.get('anleggNavn', '').strip(),
                'status': row.get('status', '').strip(),
                'capacity_mw': mw,
                'kommune': row.get('kommune', '').strip(),
            })

    geometries = read_shp(shp_path)
    for i, attrs in enumerate(csv_rows):
        if i < len(geometries) and geometries[i] is not None:
            attrs['x_utm'] = geometries[i]['x']
            attrs['y_utm'] = geometries[i]['y']
        else:
            attrs['x_utm'] = None
            attrs['y_utm'] = None

    df = pd.DataFrame(csv_rows)
    keep = []
    if include_approved:
        keep.append('Vedtatt')
    if include_planned:
        keep.extend(['Planlagt, prosjektert', 'Konsesjon søkt', 'Melding'])
    df = df[df['status'].isin(keep) & (df['capacity_mw'] > 0)].copy()
    print(f"  Loaded {len(df)} solar plants "
          f"(total: {df['capacity_mw'].sum():.0f} MW)")
    return df


def load_kommune_boundaries(csv_path, shp_path):
    """Load kommune boundaries (polygons) for Telemark."""
    csv_rows = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            csv_rows.append({
                'kommune_nr': row.get('kommNr', '').strip(),
                'kommune': row.get('kommune', '').strip(),
                'fylke_nr': row.get('fyNr', '').strip(),
                'fylke': row.get('fylke', '').strip(),
            })

    geometries = read_shp(shp_path)
    for i, attrs in enumerate(csv_rows):
        if i < len(geometries) and geometries[i] is not None:
            attrs['polygon'] = geometries[i]['points']
            attrs['parts'] = geometries[i].get('parts', [0])
        else:
            attrs['polygon'] = []
            attrs['parts'] = []

    df = pd.DataFrame(csv_rows)
    df_telemark = df[df['fylke_nr'] == '40'].copy()
    print(f"  Loaded {len(df_telemark)} Telemark kommuner")
    return df_telemark


# --------------------------------------------------------------------------
# SPATIAL UTILITIES
# --------------------------------------------------------------------------

def find_nearest_bus(x, y, buses_df, max_dist=None):
    """Find nearest bus to point (x, y). Returns (bus_id, distance_m)."""
    if x is None or y is None:
        return None, float('inf')
    dx = buses_df['x_utm'] - x
    dy = buses_df['y_utm'] - y
    distances = np.sqrt(dx**2 + dy**2)
    idx = distances.idxmin()
    dist = distances[idx]
    if max_dist is not None and dist > max_dist:
        return None, dist
    return buses_df.loc[idx, 'bus_id'], dist


def _ray_cast(x, y, polygon):
    """Ray-casting point-in-polygon test."""
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and \
           (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def point_in_polygon(x, y, polygon_points, parts=None):
    """Check if point is inside polygon (handles multi-part)."""
    if not polygon_points:
        return False
    if parts is None or len(parts) <= 1:
        return _ray_cast(x, y, polygon_points)
    # Multi-part: first ring is outer, rest are holes
    part_groups = []
    for i, start in enumerate(parts):
        end = parts[i + 1] if i + 1 < len(parts) else len(polygon_points)
        part_groups.append(polygon_points[start:end])
    inside = _ray_cast(x, y, part_groups[0])
    for ring in part_groups[1:]:
        if _ray_cast(x, y, ring):
            inside = not inside
    return inside


def assign_kommune(x, y, kommune_df):
    """Assign a point to a kommune."""
    if x is None or y is None:
        return None, None
    for _, row in kommune_df.iterrows():
        if point_in_polygon(x, y, row['polygon'], row.get('parts')):
            return row['kommune_nr'], row['kommune']
    return None, None


# --------------------------------------------------------------------------
# NETWORK BUILDING
# --------------------------------------------------------------------------

def create_buses(stations_df, kommune_df):
    """Create bus definitions from transformer stations."""
    buses = stations_df.copy()

    # Create unique bus IDs
    name_counts = {}
    bus_ids = []
    for name in buses['name']:
        clean = re.sub(r'[^\w]', '_', name).strip('_')
        if not clean:
            clean = "UNNAMED"
        name_counts[clean] = name_counts.get(clean, 0) + 1
        if name_counts[clean] > 1:
            clean = f"{clean}_{name_counts[clean]}"
        bus_ids.append(clean)
    buses['bus_id'] = bus_ids
    
    # Remove unnamed raw station rows from the topology model
    n_unnamed = (buses['bus_id'] == 'UNNAMED').sum()
    if n_unnamed > 0:
        buses = buses[buses['bus_id'] != 'UNNAMED'].copy()
        print(f"  Removed {n_unnamed} unnamed transformer-station rows")
    
    # Assign kommuner
    print("  Assigning buses to kommuner...")
    kommune_nrs, kommune_names = [], []
    for _, row in buses.iterrows():
        knr, kname = assign_kommune(row['x_utm'], row['y_utm'], kommune_df)
        kommune_nrs.append(knr)
        kommune_names.append(kname)
    buses['kommune_nr'] = kommune_nrs
    buses['kommune'] = kommune_names

    assigned = buses['kommune'].notna().sum()
    print(f"  {assigned}/{len(buses)} buses assigned to a kommune")
    return buses


def match_lines_to_buses(lines_df, buses_df, max_snap_dist=MAX_SNAP_DISTANCE):
    """Match each line's endpoints to nearest bus. Creates external buses
    for endpoints beyond max_snap_dist (border crossings)."""

    def extract_endpoint_name(line_name, position):
        if not line_name:
            return None
        parts = re.split(r'\s*-\s*', line_name, maxsplit=1)
        if len(parts) < 2:
            return None
        raw = parts[0].strip() if position == 'start' else parts[-1].strip()
        raw = re.sub(r'\s+del\s+\d+$', '', raw)
        raw = re.sub(r'\s+\d+$', '', raw)
        raw = re.sub(r'\s*\(.*\)', '', raw).strip()
        return raw

    external_buses = []
    bus0_list, bus1_list = [], []
    dist0_list, dist1_list = [], []

    for idx, line in lines_df.iterrows():
        b0, d0 = find_nearest_bus(line['start_x'], line['start_y'],
                                   buses_df, max_dist=None)
        b1, d1 = find_nearest_bus(line['end_x'], line['end_y'],
                                   buses_df, max_dist=None)

        if d0 > max_snap_dist:
            ext_label = extract_endpoint_name(line['name'], 'start')
            ext_name = f"EXT_{ext_label}" if ext_label else f"EXT_LINE{idx}_start"
            ext_name = re.sub(r'[^\w]', '_', ext_name).strip('_')
            external_buses.append({
                'bus_id': ext_name, 'name': ext_name,
                'x_utm': line['start_x'], 'y_utm': line['start_y'],
                'owner': 'External (boundary)',
                'kommune': None, 'kommune_nr': None,
            })
            b0 = ext_name

        if d1 > max_snap_dist:
            ext_label = extract_endpoint_name(line['name'], 'end')
            ext_name = f"EXT_{ext_label}" if ext_label else f"EXT_LINE{idx}_end"
            ext_name = re.sub(r'[^\w]', '_', ext_name).strip('_')
            external_buses.append({
                'bus_id': ext_name, 'name': ext_name,
                'x_utm': line['end_x'], 'y_utm': line['end_y'],
                'owner': 'External (boundary)',
                'kommune': None, 'kommune_nr': None,
            })
            b1 = ext_name

        bus0_list.append(b0)
        bus1_list.append(b1)
        dist0_list.append(d0)
        dist1_list.append(d1)

    lines_df = lines_df.copy()
    lines_df['bus0'] = bus0_list
    lines_df['bus1'] = bus1_list
    lines_df['snap_dist0'] = dist0_list
    lines_df['snap_dist1'] = dist1_list

    if external_buses:
        ext_df = pd.DataFrame(external_buses).drop_duplicates(subset='bus_id')
        print(f"  Created {len(ext_df)} external boundary buses")
    else:
        ext_df = pd.DataFrame()

    same_bus = lines_df[lines_df['bus0'] == lines_df['bus1']]
    if len(same_bus) > 0:
        print(f"  NOTE: {len(same_bus)} line segments have both endpoints "
              f"at same bus (will be skipped)")

    return lines_df, ext_df


def latlon_to_utm33(lat, lon):
    """Convert WGS84 lat/lon to EUREF89 UTM Zone 33N (x_easting, y_northing)."""
    a = 6378137.0; f = 1/298.257223563; k0 = 0.9996
    e = math.sqrt(2*f - f*f); e2 = e*e/(1 - e*e)
    lon0 = math.radians(15)
    lat_r = math.radians(lat); lon_r = math.radians(lon)
    N = a / math.sqrt(1 - e*e * math.sin(lat_r)**2)
    T = math.tan(lat_r)**2
    C = e2 * math.cos(lat_r)**2
    A = (lon_r - lon0) * math.cos(lat_r)
    M = a * ((1 - e*e/4 - 3*e**4/64 - 5*e**6/256) * lat_r
             - (3*e*e/8 + 3*e**4/32 + 45*e**6/1024) * math.sin(2*lat_r)
             + (15*e**4/256 + 45*e**6/1024) * math.sin(4*lat_r)
             - (35*e**6/3072) * math.sin(6*lat_r))
    x = k0 * N * (A + (1-T+C)*A**3/6
                   + (5-18*T+T*T+72*C-58*e2)*A**5/120) + 500000
    y = k0 * (M + N * math.tan(lat_r) * (
        A*A/2 + (5-T+9*C+4*C*C)*A**4/24
        + (61-58*T+T*T+600*C-330*e2)*A**6/720))
    return x, y


def compute_line_impedance(voltage_kv, length_m):
    """Compute r, x, s_nom from voltage level and length."""
    length_km = length_m / 1000.0
    closest_v = min(LINE_PARAMS.keys(), key=lambda v: abs(v - voltage_kv))
    params = LINE_PARAMS[closest_v]
    return (params['r_per_km'] * length_km,
            params['x_per_km'] * length_km,
            params['s_nom'])


def determine_bus_voltage(buses_df, lines_df):
    """Determine voltage level(s) of each bus from connected lines."""
    bus_voltages = {}
    for _, line in lines_df.iterrows():
        v = line['voltage_kv']
        if v <= 0:
            continue
        for bus in [line.get('bus0'), line.get('bus1')]:
            if bus and bus in buses_df['bus_id'].values:
                if bus not in bus_voltages:
                    bus_voltages[bus] = set()
                bus_voltages[bus].add(v)

    v_nominal, v_levels = [], []
    for _, row in buses_df.iterrows():
        bid = row['bus_id']
        if bid in bus_voltages:
            voltages = sorted(bus_voltages[bid], reverse=True)
            v_nominal.append(voltages[0])
            v_levels.append(voltages)
        else:
            v_nominal.append(132)
            v_levels.append([132])

    buses_df = buses_df.copy()
    buses_df['v_nom'] = v_nominal
    buses_df['voltage_levels'] = v_levels
    return buses_df


def identify_transformer_buses(buses_df):
    """Find buses with multiple voltage levels needing transformers."""
    trafo_list = []
    for _, row in buses_df.iterrows():
        levels = row.get('voltage_levels', [])
        if len(levels) > 1:
            sorted_v = sorted(levels, reverse=True)
            for i in range(len(sorted_v) - 1):
                trafo_list.append((row['bus_id'], sorted_v[i], sorted_v[i + 1]))
    return trafo_list


# --------------------------------------------------------------------------
# LINE SEGMENT MERGING
# --------------------------------------------------------------------------

def merge_line_segments(lines_df):
    """
    Merge multi-segment lines (e.g., "Bolvik-Tørdal 1 del 1" + "del 4" + "del 5")
    into single lines.

    Strategy:
    - Group segments by base name (strip "del N" suffix)
    - Parallel circuits (e.g., "Myrene - Meen 1" vs "Myrene - Meen 2") stay separate
    - For multi-segment groups, use the two farthest-apart endpoints as the
      merged line's start/end
    - Sum the lengths, concatenate geometry
    - Single segments pass through unchanged

    Returns a new DataFrame with merged lines.
    """
    from collections import defaultdict

    def get_group_key(name):
        """Group key that keeps circuit numbers but strips 'del N'."""
        if not name:
            return None  # empty names don't merge
        return re.sub(r'\s+del\s+\d+$', '', name)

    def utm_dist(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

    # Group by base name
    groups = defaultdict(list)
    for idx, row in lines_df.iterrows():
        key = get_group_key(row['name'])
        if key is None:
            key = f"_unnamed_{idx}"  # each unnamed segment stays separate
        groups[key].append(idx)

    merged_rows = []
    total_original = len(lines_df)
    total_merged_multi = 0

    for key, indices in groups.items():
        segs = lines_df.loc[indices]

        if len(indices) == 1:
            # Single segment — pass through unchanged
            merged_rows.append(lines_df.loc[indices[0]].to_dict())
            continue

        # Multi-segment group — merge
        total_merged_multi += len(indices)

        # Use first segment's metadata as base
        base = lines_df.loc[indices[0]].to_dict()

        # Clean name: remove "del N"
        clean_name = re.sub(r'\s+del\s+\d+$', '', base['name'])
        base['name'] = clean_name

        # Sum lengths
        base['length_m'] = segs['length_m'].sum()

        # Max voltage (should all be the same, but just in case)
        base['voltage_kv'] = segs['voltage_kv'].max()

        # Concatenate geometry
        all_pts = []
        for i in indices:
            pts = lines_df.loc[i, 'geometry_points']
            if pts:
                all_pts.extend(pts)
        base['geometry_points'] = all_pts

        # Find the two farthest-apart endpoints across all segments
        endpoints = []
        for i in indices:
            row = lines_df.loc[i]
            if row['start_x'] is not None:
                endpoints.append((row['start_x'], row['start_y'], i, 'start'))
            if row['end_x'] is not None:
                endpoints.append((row['end_x'], row['end_y'], i, 'end'))

        if len(endpoints) >= 2:
            best_dist = 0
            best_pair = (endpoints[0], endpoints[-1])
            for i in range(len(endpoints)):
                for j in range(i+1, len(endpoints)):
                    d = utm_dist(endpoints[i][:2], endpoints[j][:2])
                    if d > best_dist:
                        best_dist = d
                        best_pair = (endpoints[i], endpoints[j])

            base['start_x'] = best_pair[0][0]
            base['start_y'] = best_pair[0][1]
            base['end_x'] = best_pair[1][0]
            base['end_y'] = best_pair[1][1]

        merged_rows.append(base)

    result = pd.DataFrame(merged_rows)

    n_groups = len(groups)
    n_multi = sum(1 for v in groups.values() if len(v) > 1)
    n_single = n_groups - n_multi
    print(f"  Merged {total_original} segments -> {len(result)} lines")
    print(f"    {n_single} single-segment lines (unchanged)")
    print(f"    {n_multi} multi-segment groups merged "
          f"({total_merged_multi} segments)")

    return result.reset_index(drop=True)


def add_external_grid_connections(network, bus_registry):
    """
    Add external grid connections at all boundary buses.
    These represent power exchange with the rest of Norway.
    
    Each external bus gets a generator that can both import (positive)
    and export (negative) power, modelling the external grid as an
    infinite bus behind an impedance (the existing line to the border).
    """
    print("\nAdding external grid connections...")
    
    ext_buses = [b for b in network.buses.index if b.startswith('EXT_')]
    
    if not ext_buses:
        print("  No external buses found!")
        return
    
    for bus in ext_buses:
        v_nom = network.buses.loc[bus, 'v_nom']
        
        # Capacity matches the line thermal limit (line is the bottleneck)
        if v_nom >= 400:
            p_nom = 1500  # MW — matches 420 kV line s_nom
        elif v_nom >= 200:
            p_nom = 1000  # MW — matches 300 kV line s_nom
        elif v_nom >= 100:
            p_nom = 280   # MW — matches 132 kV line s_nom
        else:
            p_nom = 100   # MW — matches 66 kV line s_nom
        
        gen_name = f"GRID_{bus}"
        network.add("Generator",
                     gen_name,
                     bus=bus,
                     p_nom=p_nom,
                     p_min_pu=-1,  # allows export (negative generation)
                     carrier="external_grid",
                     marginal_cost=50)  # higher cost than hydro, so local gen used first
    
    print(f"  {len(ext_buses)} external grid connections added")
    
    # Summary by voltage level
    for v in sorted(network.buses.loc[ext_buses, 'v_nom'].unique(), reverse=True):
        v_buses = [b for b in ext_buses if network.buses.loc[b, 'v_nom'] == v]
        print(f"    {int(v):>4d} kV: {len(v_buses)} connections")


def remove_buses_from_buses_df(buses_df, bus_ids_to_remove):
    """Remove raw bus rows from buses_df by bus_id."""
    bus_ids_to_remove = set(bus_ids_to_remove)
    before = len(buses_df)
    buses_df = buses_df[~buses_df['bus_id'].isin(bus_ids_to_remove)].copy()
    removed = before - len(buses_df)
    if removed > 0:
        print(f"  Removed {removed} rows from buses_df")
    return buses_df


def clean_all_lines(all_lines):
    """Remove known bad raw line rows and any lines touching UNNAMED."""
    print("\nCleaning raw merged lines...")

    before = len(all_lines)
    all_lines = all_lines.drop(index=BAD_ALL_LINE_INDICES, errors='ignore').copy()

    all_lines = all_lines[
        all_lines['bus0'].notna() &
        all_lines['bus1'].notna() &
        (all_lines['bus0'] != 'UNNAMED') &
        (all_lines['bus1'] != 'UNNAMED')
    ].copy()

    removed = before - len(all_lines)
    print(f"  Removed {removed} bad/unnamed raw line rows")
    return all_lines.reset_index(drop=True)


def remove_network_buses_and_components(network, buses_to_remove):
    """Remove buses and attached lines/links/generators."""
    buses_to_remove = [b for b in buses_to_remove if b in network.buses.index]
    if not buses_to_remove:
        return

    lines_to_remove = network.lines[
        network.lines['bus0'].isin(buses_to_remove) |
        network.lines['bus1'].isin(buses_to_remove)
    ].index.tolist()

    links_to_remove = network.links[
        network.links['bus0'].isin(buses_to_remove) |
        network.links['bus1'].isin(buses_to_remove)
    ].index.tolist()

    gens_to_remove = network.generators[
        network.generators['bus'].isin(buses_to_remove)
    ].index.tolist()

    if len(network.loads) > 0:
        loads_to_remove = network.loads[
            network.loads['bus'].isin(buses_to_remove)
        ].index.tolist()
    else:
        loads_to_remove = []

    for name in lines_to_remove:
        network.remove("Line", name)
    for name in links_to_remove:
        network.remove("Link", name)
    for name in gens_to_remove:
        network.remove("Generator", name)
    for name in loads_to_remove:
        network.remove("Load", name)
    for name in buses_to_remove:
        network.remove("Bus", name)

    print(f"  Removed {len(buses_to_remove)} buses from network")


def get_active_buses_df_for_generation(buses_df, network):
    """
    Keep only raw buses whose corresponding PyPSA buses still exist,
    so generation is not assigned to removed/orphan buses.
    """
    active_bus_ids = set()

    for raw_id in buses_df['bus_id']:
        if raw_id in network.buses.index:
            active_bus_ids.add(raw_id)
            continue
        if any(b.startswith(raw_id + "_") for b in network.buses.index):
            active_bus_ids.add(raw_id)

    result = buses_df[buses_df['bus_id'].isin(active_bus_ids)].copy()
    print(f"  Active buses available for generation assignment: {len(result)}")
    return result


def remap_generator_bus(network, gen_name, new_bus):
    """Move an already-added generator to a new bus."""
    if gen_name in network.generators.index and new_bus in network.buses.index:
        network.generators.loc[gen_name, 'bus'] = new_bus
        return True
    return False

def inspect_connected_components(network):
    """Print buses in each connected component."""
    adj = {}
    for _, line in network.lines.iterrows():
        adj.setdefault(line['bus0'], set()).add(line['bus1'])
        adj.setdefault(line['bus1'], set()).add(line['bus0'])
    for _, link in network.links.iterrows():
        adj.setdefault(link['bus0'], set()).add(link['bus1'])
        adj.setdefault(link['bus1'], set()).add(link['bus0'])

    visited = set()
    components = []

    for bus in network.buses.index:
        if bus in visited:
            continue
        stack = [bus]
        comp = set()
        while stack:
            b = stack.pop()
            if b in visited:
                continue
            visited.add(b)
            comp.add(b)
            stack.extend(adj.get(b, []))
        if comp:
            components.append(comp)

    components = sorted(components, key=len, reverse=True)

    print("\n" + "=" * 60)
    print("CONNECTED COMPONENT DETAILS")
    print("=" * 60)
    for i, comp in enumerate(components, 1):
        print(f"\nComponent {i} ({len(comp)} buses):")
        print(", ".join(sorted(comp)))

def build_network(buses_df, transmission_lines, regional_lines,
                  hydro_df, solar_df):
    """
    Build the PyPSA network TOPOLOGY.
    Includes: buses, lines, transformer links, generators.
    Does NOT include: loads, slack bus, or any solving.
    """
    network = pypsa.Network()
    network.set_snapshots(pd.date_range("2024-01-01", periods=1, freq="h"))

    print("\n" + "=" * 60)
    print("BUILDING NETWORK TOPOLOGY")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Combine and merge multi-segment lines
    # ------------------------------------------------------------------
    all_lines = pd.concat([transmission_lines, regional_lines],
                          ignore_index=True)
    print(f"\nTotal line segments: {len(all_lines)}")

    print("\nMerging multi-segment lines...")
    all_lines = merge_line_segments(all_lines)

    # ------------------------------------------------------------------
    # 2. Match line endpoints to buses
    # ------------------------------------------------------------------
    print("\nMatching line endpoints to stations...")
    all_lines, ext_buses = match_lines_to_buses(all_lines, buses_df)
    all_lines = clean_all_lines(all_lines)

    if not ext_buses.empty:
        for col in buses_df.columns:
            if col not in ext_buses.columns:
                ext_buses[col] = None
        buses_df = pd.concat([buses_df, ext_buses[buses_df.columns]],
                             ignore_index=True)

    
    # Remove raw buses known to be invalid or to be replaced
    buses_to_drop_from_raw = set(SAFE_REMOVE_BUSES) | set(BUS_REMAP.keys()) | {'UNNAMED'}
    buses_df = remove_buses_from_buses_df(buses_df, buses_to_drop_from_raw)
    
    # ------------------------------------------------------------------
    # 3. Determine bus voltage levels
    # ------------------------------------------------------------------
    print("Determining bus voltage levels...")
    buses_df = determine_bus_voltage(buses_df, all_lines)

    # ------------------------------------------------------------------
    # 4. Add buses (split multi-voltage stations into sub-buses)
    # ------------------------------------------------------------------
    print(f"\nAdding {len(buses_df)} buses...")
    bus_registry = {}  # maps (bus_id, voltage) -> pypsa_bus_name

    for _, row in buses_df.iterrows():
        bid = row['bus_id']
        levels = row.get('voltage_levels', [row.get('v_nom', 132)])

        if len(levels) > 1:
            for v in levels:
                sub_name = f"{bid}_{v}"
                bus_registry[(bid, v)] = sub_name
                network.add("Bus", sub_name, v_nom=v,
                            x=row.get('x_utm', 0),
                            y=row.get('y_utm', 0),
                            carrier="AC")
        else:
            v = levels[0] if levels else 132
            bus_registry[(bid, v)] = bid
            network.add("Bus", bid, v_nom=v,
                        x=row.get('x_utm', 0),
                        y=row.get('y_utm', 0),
                        carrier="AC")

    print(f"  {len(network.buses)} PyPSA buses "
          f"(including sub-buses for multi-voltage stations)")

    # ------------------------------------------------------------------
    # 5. Add transformer links at multi-voltage stations
    # ------------------------------------------------------------------
    trafo_list = identify_transformer_buses(buses_df)
    print(f"\nAdding {len(trafo_list)} transformer links...")

    for bus_id, v_high, v_low in trafo_list:
        bus_high = bus_registry.get((bus_id, v_high))
        bus_low = bus_registry.get((bus_id, v_low))
        if bus_high and bus_low:
            capacity = TRANSFORMER_CAPACITY.get(
                (v_high, v_low), 200)  # default 200 MVA
            trafo_name = f"TR_{bus_id}_{v_high}_{v_low}"
            network.add("Link", trafo_name,
                        bus0=bus_high, bus1=bus_low,
                        p_nom=capacity,
                        p_min_pu=-1,
                        efficiency=1.0)

    print(f"  {len(network.links)} transformers") ### IS THIS CORRECT? ###
    
    # Remove orphan links referencing non-existent buses
    orphan_links = []
    for link in network.links.index:
        if (network.links.loc[link, 'bus0'] not in network.buses.index or
            network.links.loc[link, 'bus1'] not in network.buses.index):
            orphan_links.append(link)
    if orphan_links:
        for link in orphan_links:
            network.remove("Link", link)
        print(f"  Removed {len(orphan_links)} orphan links: {orphan_links}")

    # ------------------------------------------------------------------
    # 6. Add lines
    # ------------------------------------------------------------------
    def resolve_bus(bus_id, voltage):
        key = (bus_id, voltage)
        if key in bus_registry:
            return bus_registry[key]
        station_keys = [k for k in bus_registry if k[0] == bus_id]
        if station_keys:
            closest = min(station_keys, key=lambda k: abs(k[1] - voltage))
            return bus_registry[closest]
        if bus_id in network.buses.index:
            return bus_id
        return None

    print("\nAdding lines...")
    line_count, skipped = 0, 0
    for idx, line in all_lines.iterrows():
        b0, b1 = line.get('bus0'), line.get('bus1')
        v = line['voltage_kv'] if line['voltage_kv'] > 0 else 132

        if b0 is None or b1 is None:
            skipped += 1; continue

        bus0_r = resolve_bus(b0, v)
        bus1_r = resolve_bus(b1, v)

        if bus0_r is None or bus1_r is None:
            skipped += 1; continue
        if bus0_r == bus1_r:
            skipped += 1; continue

        r, x, s_nom = compute_line_impedance(v, line['length_m'])

        line_name = line['name'] if line['name'] else f"LINE_{idx}"
        if line_name in network.lines.index:
            line_name = f"{line_name}_{idx}"

        network.add("Line", line_name,
                     bus0=bus0_r, bus1=bus1_r,
                     r=r, x=x, s_nom=s_nom,
                     length=line['length_m'] / 1000.0)
        line_count += 1
    

    print(f"  {line_count} lines added ({skipped} skipped)")
    
    # ------------------------------------------------------------------
    # 6B. Add manually restored internal lines
    # ------------------------------------------------------------------
    
    # Missing 132 kV line: TINNESGATA - Såheim (ca. 50 km)
    # Note: bus is still named Hydro_Rjukan_Næringspark here; renamed to Såheim_132 later
    if 'TINNESGATA' in network.buses.index and 'Hydro_Rjukan_Næringspark' in network.buses.index:
        if 'TINNESGATA_Saheim_132_manual' not in network.lines.index:
            length_m = 50000
            r, x, s_nom = compute_line_impedance(132, length_m)
            network.add(
                "Line",
                "TINNESGATA_Saheim_132_manual",
                bus0="TINNESGATA",
                bus1="Hydro_Rjukan_Næringspark",
                r=r,
                x=x,
                s_nom=s_nom,
                length=length_m / 1000.0
                )
            print("  Added manual 132 kV line: TINNESGATA - Såheim")

    # Missing 132 kV line: TINNESGATA - Hjartdøla (ca. 30 km)
    if 'TINNESGATA' in network.buses.index and 'Hjartdøla' in network.buses.index:
        if 'TINNESGATA_Hjartdola_132_manual' not in network.lines.index:
            length_m = 30000
            r, x, s_nom = compute_line_impedance(132, length_m)
            network.add(
                "Line",
                "TINNESGATA_Hjartdola_132_manual",
                bus0="TINNESGATA",
                bus1="Hjartdøla",
                r=r,
                x=x,
                s_nom=s_nom,
                length=length_m / 1000.0
                )
            print("  Added manual 132 kV line: TINNESGATA - Hjartdøla")

    # Missing 420 kV line: Rjukan_420 - Vemorktoppen_420 (ca. 10 km)
    if 'Rjukan_420' in network.buses.index and 'Vemorktoppen_420' in network.buses.index:
        if 'Rjukan_420_Vemorktoppen_420_manual' not in network.lines.index:
            length_m = 10000
            r, x, s_nom = compute_line_impedance(420, length_m)
            network.add(
                "Line",
                "Rjukan_420_Vemorktoppen_420_manual",
                bus0="Rjukan_420",
                bus1="Vemorktoppen_420",
                r=r,
                x=x,
                s_nom=s_nom,
                length=length_m / 1000.0
            )
            print("  Added manual 420 kV line: Rjukan_420 - Vemorktoppen_420")
    
    # ------------------------------------------------------------------
    # 6C. Fix Grenland–Tørdal–Einangsmoen 132 kV corridor
    # ------------------------------------------------------------------

    # Remove misclassified lines in the corridor
    bad_corridor_lines = [
        "Bjørgedalen-Einangsmoen 1",
        "Bjørgedalen-Einangsmoen 2",
        "Bolvik-Einangsmoen 2",
    ]

    removed_bad_corridor_lines = 0
    for line_name in bad_corridor_lines:
        if line_name in network.lines.index:
            network.remove("Line", line_name)
            removed_bad_corridor_lines += 1

    if removed_bad_corridor_lines > 0:
        print(f"  Removed {removed_bad_corridor_lines} bad Grenland–Tørdal–Einangsmoen corridor lines")

    # Add second parallel 132 kV circuit through Tørdal and SKRIMSDALEN

    if 'Grenland_132' in network.buses.index and 'Tørdal' in network.buses.index:
        if 'Grenland_Tordal_132_parallel_manual' not in network.lines.index:
            length_m = 40903.889301
            r, x, s_nom = compute_line_impedance(132, length_m)
            network.add(
                "Line",
                "Grenland_Tordal_132_parallel_manual",
                bus0="Grenland_132",
                bus1="Tørdal",
                r=r,
                x=x,
                s_nom=s_nom,
                length=length_m / 1000.0
            )
            print("  Added parallel 132 kV line: Grenland_132 - Tørdal")

    if 'Tørdal' in network.buses.index and 'Einangsmoen' in network.buses.index:
        if 'Tordal_Einangsmoen_132_parallel_manual' not in network.lines.index:
            length_m = 40535.273712
            r, x, s_nom = compute_line_impedance(132, length_m)
            network.add(
                "Line",
                "Tordal_Einangsmoen_132_parallel_manual",
                bus0="Tørdal",
                bus1="Einangsmoen",
                r=r,
                x=x,
                s_nom=s_nom,
                length=length_m / 1000.0
            )
            print("  Added parallel 132 kV line: Tørdal - Einangsmoen")

    if 'Einangsmoen' in network.buses.index and 'SKRIMSDALEN' in network.buses.index:
        if 'Einangsmoen_Skrimsdalen_132_parallel_manual' not in network.lines.index:
            length_m = 11928.819108
            r, x, s_nom = compute_line_impedance(132, length_m)
            network.add(
                "Line",
                "Einangsmoen_Skrimsdalen_132_parallel_manual",
                bus0="Einangsmoen",
                bus1="SKRIMSDALEN",
                r=r,
                x=x,
                s_nom=s_nom,
                length=length_m / 1000.0
            )
            print("  Added parallel 132 kV line: Einangsmoen - SKRIMSDALEN")    
    
    # Restore external continuation west of SKRIMSDALEN
    if 'SKRIMSDALEN' in network.buses.index and 'EXT_Bjørgedalen' in network.buses.index:
        if 'SKRIMSDALEN_EXT_Bjorgedalen_manual' not in network.lines.index:
            length_m = 32615.761273
            r, x, s_nom = compute_line_impedance(132, length_m)
            network.add(
                "Line",
                "SKRIMSDALEN_EXT_Bjorgedalen_manual",
                bus0="SKRIMSDALEN",
                bus1="EXT_Bjørgedalen",
                r=r,
                x=x,
                s_nom=s_nom,
                length=length_m / 1000.0
                )
            print("  Added manual external 132 kV line: SKRIMSDALEN - EXT_Bjørgedalen")
    
    if 'Opdalen' in network.buses.index and 'Sørtveit_132' in network.buses.index:
        network.add("Line", "Opdalen_Sørtveit_cable",
                     bus0="Opdalen", bus1="Sørtveit_132",
                     r=0.001, x=0.01, s_nom=280,
                     length=0.1)
        print("  Added manual cable: Opdalen - Sørtveit (underground)")

    # ------------------------------------------------------------------
    # Bamble 300 kV bus and Bamble-Porsgrunn 300 kV line (NVE + OpenInfraMap)
    # ------------------------------------------------------------------
    # NVE data has the 300 kV line but it was skipped because Bamble had no
    # 300 kV bus. OpenInfraMap confirms 420/300 kV transformer at Bamble.
    # ------------------------------------------------------------------
    print("\n  Adding Bamble 300 kV level (OpenInfraMap verified)...")

    if 'Bamble_300' not in network.buses.index:
        bamble_x = network.buses.loc['Bamble', 'x']
        bamble_y = network.buses.loc['Bamble', 'y']
        network.add("Bus", "Bamble_300", x=bamble_x, y=bamble_y, v_nom=300)
        print("    Added bus: Bamble_300")

    if 'TR_Bamble_420_300' not in network.links.index:
        network.add("Link", "TR_Bamble_420_300",
                     bus0="Bamble", bus1="Bamble_300",
                     p_nom=TRANSFORMER_CAPACITY.get((420, 300), 600),
                     p_min_pu=-1, efficiency=1.0)
        print("    Added transformer: Bamble 420/300 kV (600 MVA)")

    if 'Bamble_Porsgrunn_300' not in network.lines.index:
        r_per_km = LINE_PARAMS[300]['r_per_km']
        x_per_km = LINE_PARAMS[300]['x_per_km']
        length_km = 10.3  # from NVE data
        network.add("Line", "Bamble_Porsgrunn_300",
                     bus0="Bamble_300", bus1="Porsgrunn_300",
                     r=r_per_km * length_km, x=x_per_km * length_km,
                     s_nom=1000, length=length_km)
        print("    Added 300 kV line: Bamble - Porsgrunn (10.3 km)")

    # ------------------------------------------------------------------
    # Sørtveit correction (OpenInfraMap verified)
    # ------------------------------------------------------------------
    # Sørtveit is 132 kV only. The 420 kV line (Hasle-Rød) and 300 kV line
    # (Rød-Tveiten) go directly to Rød, not through Sørtveit.
    # ------------------------------------------------------------------
    print("\n  Correcting Sørtveit/Rød topology (OpenInfraMap verified)...")

    # Reroute Hasle-Rød 420 kV from Sørtveit_420 to Rød_420
    for line_name in network.lines.index:
        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']
        if bus0 == 'Sørtveit_420' or bus1 == 'Sørtveit_420':
            if bus0 == 'Sørtveit_420':
                network.lines.loc[line_name, 'bus0'] = 'Rød_420'
            else:
                network.lines.loc[line_name, 'bus1'] = 'Rød_420'
            print(f"    Rerouted {line_name} → Rød_420")

    # Remove Sørtveit transformers (420/300 and 300/132)
    for link_name in list(network.links.index):
        if 'Sørtveit' in link_name:
            network.remove("Link", link_name)
            print(f"    Removed transformer: {link_name}")

    # Add 300 kV external line: Rød - Tveiten
    if 'EXT_Tveiten' not in network.buses.index:
        # Place right next to EXT_Rød with small south offset for separation
        network.add("Bus", "EXT_Tveiten", x=253922, y=6588130,
                     v_nom=300)
        print("    Added bus: EXT_Tveiten")
    if 'Rod_Tveiten_300' not in network.lines.index:
        r_per_km = LINE_PARAMS[300]['r_per_km']
        x_per_km = LINE_PARAMS[300]['x_per_km']
        length_km = 77  # estimated from OpenInfraMap
        network.add("Line", "Rod_Tveiten_300",
                     bus0="Rød_300", bus1="EXT_Tveiten",
                     r=r_per_km * length_km, x=x_per_km * length_km,
                     s_nom=1000, length=length_km)
        print("    Added 300 kV line: Rød - Tveiten (external)")

    print("  Sørtveit corrected: 132 kV only, Hasle→Rød 420 kV, Tveiten→Rød 300 kV")

    # ------------------------------------------------------------------
    # Vemorktoppen correction (OpenInfraMap verified)
    # ------------------------------------------------------------------
    # Vemorktoppen is 300 kV only. The 420 kV line (Kvilldal-Rjukan)
    # goes directly to Rjukan, not through Vemorktoppen.
    # ------------------------------------------------------------------
    print("\n  Correcting Vemorktoppen/Rjukan topology...")

    # Reroute Kvilldal-Rjukan from Vemorktoppen_420 to Rjukan_420
    for line_name in list(network.lines.index):
        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']
        if bus0 == 'Vemorktoppen_420' or bus1 == 'Vemorktoppen_420':
            # Skip the manual Rjukan-Vemorktoppen line — will be removed
            if 'Vemorktoppen_420_manual' in line_name:
                continue
            if bus0 == 'Vemorktoppen_420':
                network.lines.loc[line_name, 'bus0'] = 'Rjukan_420'
            else:
                network.lines.loc[line_name, 'bus1'] = 'Rjukan_420'
            print(f"    Rerouted {line_name} → Rjukan_420")

    # Remove Rjukan-Vemorktoppen 420 kV manual line (no longer needed)
    if 'Rjukan_420_Vemorktoppen_420_manual' in network.lines.index:
        network.remove("Line", "Rjukan_420_Vemorktoppen_420_manual")
        print("    Removed line: Rjukan_420_Vemorktoppen_420_manual")

    # Remove Vemorktoppen 420/300 transformer
    if 'TR_Vemorktoppen_420_300' in network.links.index:
        network.remove("Link", "TR_Vemorktoppen_420_300")
        print("    Removed transformer: TR_Vemorktoppen_420_300")

    print("  Vemorktoppen corrected: 300 kV only, Kvilldal→Rjukan 420 kV direct")

    # ------------------------------------------------------------------
    # Transformer capacity overrides (OpenInfraMap verified)
    # ------------------------------------------------------------------
    transformer_overrides = {
        'TR_Rød_300_132': 1050,      # 250+300+200+300 MVA
        'TR_Grenland_420_132': 600,  # 2× 300 MVA
        'TR_Porsgrunn_300_132': 800, # 2× 400 MVA (unknown capacity, 2 transformers)
    }
    for tr_name, capacity in transformer_overrides.items():
        if tr_name in network.links.index:
            old = network.links.loc[tr_name, 'p_nom']
            network.links.loc[tr_name, 'p_nom'] = capacity
            print(f"    Transformer {tr_name}: {old:.0f} → {capacity} MVA")

    # ------------------------------------------------------------------
    # Herøya area detailed topology (from OpenInfraMap verification)
    # ------------------------------------------------------------------
    # Herøy (NVE name) is a cable transition substation on the mainland
    # where overhead lines from Porsgrunn transition to underground cables.
    # No transformer between 300/132 kV — separate cables feed each island
    # station. Herøya 3 is the 300 kV station, Herøya 1 is 132 kV,
    # and Herøya 2 is split into 2a (north) and 2b (south).
    # Knardalstrand is the 132 kV switching station where overhead lines
    # from the south arrive.
    # ------------------------------------------------------------------
    print("\n  Rebuilding Herøya area topology (OpenInfraMap verified)...")

    # Remove TR_Herøy_300_132 — no transformer exists between voltage levels
    # Herøy is a cable transition station with separate 300 kV and 132 kV buses
    if 'TR_Herøy_300_132' in network.links.index:
        network.remove("Link", "TR_Herøy_300_132")
        print("    Removed transformer: TR_Herøy_300_132 (no inter-voltage transformer)")

    # Herøy_132 and Herøy_300 stay as cable transition buses (no loads)

    # Rename Herøy_300 → cable transition station; add Herøya_3_300 as the
    # actual 300 kV station on the island
    heroya3_xy = latlon_to_utm33(59.11712, 9.63384)
    if 'Herøya_3_300' not in network.buses.index:
        network.add("Bus", "Herøya_3_300", v_nom=300, x=heroya3_xy[0], y=heroya3_xy[1])
        print("    Added bus: Herøya_3_300")

    # Reroute Porsgrunn-Herøy 300 kV line: keep it ending at Herøy_300
    # (cable transition), then add cable from Herøy_300 → Herøya_3_300
    # The NVE "Porsgrunn - Herøya" line is the overhead part ending at Herøy

    # Add new buses
    knardalstrand_xy = latlon_to_utm33(59.12902, 9.60897)
    heroya2a_xy = latlon_to_utm33(59.12331, 9.62289)  # north
    heroya2b_xy = latlon_to_utm33(59.12256, 9.62210)  # south
    heroya1_xy = latlon_to_utm33(59.11804, 9.62887)

    for bus_name, xy in [('Knardalstrand_132', knardalstrand_xy),
                         ('Herøya_2a_132', heroya2a_xy),
                         ('Herøya_2b_132', heroya2b_xy),
                         ('Herøya_1_132', heroya1_xy)]:
        if bus_name not in network.buses.index:
            network.add("Bus", bus_name, v_nom=132, x=xy[0], y=xy[1])
            print(f"    Added bus: {bus_name}")

    # Remove old Herøya_2_132 if it exists (replaced by 2a and 2b)
    # First move any loads/generators referencing it
    for gen in list(network.generators.index):
        if network.generators.loc[gen, 'bus'] == 'Herøya_2_132':
            network.generators.loc[gen, 'bus'] = 'Herøya_2a_132'
            print(f"    Moved generator {gen}: Herøya_2_132 → Herøya_2a_132")
    if 'Herøya_2_132' in network.buses.index:
        network.remove("Bus", "Herøya_2_132")
        print("    Removed bus: Herøya_2_132 (split into 2a and 2b)")

    # Reroute existing lines that go to Roligheten_132 → Knardalstrand_132
    # (mainland overhead lines actually terminate at Knardalstrand, not Roligheten)
    for line_name in list(network.lines.index):
        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']
        if bus0 == 'Roligheten_132' and bus1 not in ['Knardalstrand_132']:
            network.lines.loc[line_name, 'bus0'] = 'Knardalstrand_132'
            print(f"    Rerouted {line_name}: {bus0} → Knardalstrand_132")
        elif bus1 == 'Roligheten_132' and bus0 not in ['Knardalstrand_132']:
            network.lines.loc[line_name, 'bus1'] = 'Knardalstrand_132'
            print(f"    Rerouted {line_name}: {bus1} → Knardalstrand_132")

    # Cable parameters: 132 kV underground cables
    cable_r_per_km = 0.067
    cable_x_per_km = 0.340
    cable_s_nom = 280

    # 300 kV cable parameters
    cable_300_r_per_km = LINE_PARAMS[300]['r_per_km']
    cable_300_x_per_km = LINE_PARAMS[300]['x_per_km']
    cable_300_s_nom = LINE_PARAMS[300]['s_nom']

    # Herøy_300 → Herøya_3_300: 300 kV cable (~0.4 km)
    if 'Heroy_Heroya3_cable' not in network.lines.index:
        network.add("Line", "Heroy_Heroya3_cable",
                    bus0="Herøy_300", bus1="Herøya_3_300",
                    r=cable_300_r_per_km * 0.4, x=cable_300_x_per_km * 0.4,
                    s_nom=cable_300_s_nom, length=0.4)
        print("    Added 300 kV cable: Herøy → Herøya 3 (~0.4 km)")

    # Herøy_132 → Herøya_1_132: 132 kV cable (~0.7 km)
    # Overhead line from Porsgrunn ends at Herøy, then cable to Herøya 1
    if 'Heroy_Heroya1_cable' not in network.lines.index:
        network.add("Line", "Heroy_Heroya1_cable",
                    bus0="Herøy_132", bus1="Herøya_1_132",
                    r=cable_r_per_km * 0.7, x=cable_x_per_km * 0.7,
                    s_nom=cable_s_nom, length=0.7)
        print("    Added 132 kV cable: Herøy → Herøya 1 (~0.7 km)")

    # Knardalstrand → Herøya 2a (north): 2 × 132 kV overhead lines (~1.0 km)
    for i in [1, 2]:
        name = f"Knardalstrand_Heroya2a_line_{i}"
        if name not in network.lines.index:
            network.add("Line", name,
                        bus0="Knardalstrand_132", bus1="Herøya_2a_132",
                        r=cable_r_per_km * 1.0, x=cable_x_per_km * 1.0,
                        s_nom=cable_s_nom, length=1.0)
    print("    Added 2 × 132 kV overhead lines: Knardalstrand → Herøya 2a (north)")

    # Knardalstrand → Herøya 2b (south): 2 × 132 kV overhead lines (~1.1 km)
    for i in [1, 2]:
        name = f"Knardalstrand_Heroya2b_line_{i}"
        if name not in network.lines.index:
            network.add("Line", name,
                        bus0="Knardalstrand_132", bus1="Herøya_2b_132",
                        r=cable_r_per_km * 1.1, x=cable_x_per_km * 1.1,
                        s_nom=cable_s_nom, length=1.1)
    print("    Added 2 × 132 kV overhead lines: Knardalstrand → Herøya 2b (south)")

    # Knardalstrand → Roligheten: 1 × 132 kV cable (~0.6 km)
    if 'Knardalstrand_Roligheten_cable' not in network.lines.index:
        network.add("Line", "Knardalstrand_Roligheten_cable",
                    bus0="Knardalstrand_132", bus1="Roligheten_132",
                    r=cable_r_per_km * 0.6, x=cable_x_per_km * 0.6,
                    s_nom=cable_s_nom, length=0.6)
        print("    Added 1 × 132 kV cable: Knardalstrand → Roligheten")

    # Roligheten → Herøya 2a (north): 1 × 132 kV cable (~0.5 km)
    if 'Roligheten_Heroya2a_cable' not in network.lines.index:
        network.add("Line", "Roligheten_Heroya2a_cable",
                    bus0="Roligheten_132", bus1="Herøya_2a_132",
                    r=cable_r_per_km * 0.5, x=cable_x_per_km * 0.5,
                    s_nom=cable_s_nom, length=0.5)
        print("    Added 1 × 132 kV cable: Roligheten → Herøya 2a (north)")

    # Knardalstrand → Herøya 1: 1 × 132 kV cable (~1.2 km)
    if 'Knardalstrand_Heroya1_cable' not in network.lines.index:
        network.add("Line", "Knardalstrand_Heroya1_cable",
                    bus0="Knardalstrand_132", bus1="Herøya_1_132",
                    r=cable_r_per_km * 1.2, x=cable_x_per_km * 1.2,
                    s_nom=cable_s_nom, length=1.2)
        print("    Added 1 × 132 kV cable: Knardalstrand → Herøya 1")

    print("  Herøya area: 5 buses, overhead lines + cables rebuilt")
        
    # Brevik 24kV is the distribution bus at Brevik — connected internally
    if 'Brevik_24kV' in network.buses.index and 'Brevik' in network.buses.index:
        network.add("Line", "Brevik_24kV_cable",
                     bus0="Brevik_24kV", bus1="Brevik",
                     r=0.001, x=0.01, s_nom=100,
                     length=0.1)
        print("  Added manual cable: Brevik_24kV - Brevik (internal)")

    # Reroute Brevik-Langesund overhead line from Brevik_24kV to main Brevik bus
    for line_name in network.lines.index:
        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']
        if bus0 == 'Brevik_24kV' and bus1 == 'Langesund':
            network.lines.loc[line_name, 'bus0'] = 'Brevik'
            print(f"  Rerouted {line_name}: Brevik_24kV → Brevik (132 kV)")
        elif bus1 == 'Brevik_24kV' and bus0 == 'Langesund':
            network.lines.loc[line_name, 'bus1'] = 'Brevik'
            print(f"  Rerouted {line_name}: Brevik_24kV → Brevik (132 kV)")

    # ------------------------------------------------------------------
    # Voll / Bolvik / Grenland 132 kV line corrections
    # ------------------------------------------------------------------
    # Voll should only have: 2× G4 lines to Grenland_132 + 1 line to Haugholt
    # ------------------------------------------------------------------
    print("\n  Correcting Voll/Bolvik area lines...")

    # Remove Bolvik - Herum (dead-end spur, no visible connection at Herum)
    if 'Bolvik - Herum' in network.lines.index:
        network.remove("Line", "Bolvik - Herum")
        print("    Removed line: Bolvik - Herum (dead-end spur)")

    # Bolvik - Rafnes del 1: Grenland_132 → Voll → should be Grenland_132 → Rønningen
    if 'Bolvik - Rafnes del 1' in network.lines.index:
        network.lines.loc['Bolvik - Rafnes del 1', 'bus1'] = 'RØNNINGEN_TRANSFORMATORSTASJON'
        print("    Rerouted Bolvik - Rafnes del 1: Voll → RØNNINGEN_TRANSFORMATORSTASJON")

    # Knardalstrand - Rafnes: RØNNINGEN → Voll → should be Knardalstrand_132 → Rønningen
    if 'Knardalstrand - Rafnes' in network.lines.index:
        network.lines.loc['Knardalstrand - Rafnes', 'bus0'] = 'Knardalstrand_132'
        network.lines.loc['Knardalstrand - Rafnes', 'bus1'] = 'RØNNINGEN_TRANSFORMATORSTASJON'
        print("    Rerouted Knardalstrand - Rafnes: Knardalstrand_132 → RØNNINGEN_TRANSFORMATORSTASJON")

    # ------------------------------------------------------------------
    # Såheim / Frøystul / Hydro Rjukan Næringspark area
    # ------------------------------------------------------------------
    # Hydro_Rjukan_Næringspark (from NVE) is actually Såheim transformer
    # station. Hydro Rjukan Næringspark is a separate bus 1 km away.
    # Frøystul kraftverk has its own 132 kV transformer station connected
    # to Såheim.
    # ------------------------------------------------------------------
    print("\n  Rebuilding Såheim/Frøystul area topology...")

    # Rename Hydro_Rjukan_Næringspark → Såheim_132
    if 'Hydro_Rjukan_Næringspark' in network.buses.index:
        old_xy = (network.buses.loc['Hydro_Rjukan_Næringspark', 'x'],
                  network.buses.loc['Hydro_Rjukan_Næringspark', 'y'])
        network.add("Bus", "Såheim_132", v_nom=132, x=old_xy[0], y=old_xy[1])

        # Reroute all lines referencing the old bus
        for line_name in list(network.lines.index):
            if network.lines.loc[line_name, 'bus0'] == 'Hydro_Rjukan_Næringspark':
                network.lines.loc[line_name, 'bus0'] = 'Såheim_132'
            if network.lines.loc[line_name, 'bus1'] == 'Hydro_Rjukan_Næringspark':
                network.lines.loc[line_name, 'bus1'] = 'Såheim_132'

        # Reroute generators
        for gen in list(network.generators.index):
            if network.generators.loc[gen, 'bus'] == 'Hydro_Rjukan_Næringspark':
                network.generators.loc[gen, 'bus'] = 'Såheim_132'

        # Reroute links (transformers)
        for link in list(network.links.index):
            if network.links.loc[link, 'bus0'] == 'Hydro_Rjukan_Næringspark':
                network.links.loc[link, 'bus0'] = 'Såheim_132'
            if network.links.loc[link, 'bus1'] == 'Hydro_Rjukan_Næringspark':
                network.links.loc[link, 'bus1'] = 'Såheim_132'

        network.remove("Bus", "Hydro_Rjukan_Næringspark")
        print("    Renamed Hydro_Rjukan_Næringspark → Såheim_132")

    # Add Hydro Rjukan Næringspark as separate bus, 1 km from Såheim
    saheim_xy = (network.buses.loc['Såheim_132', 'x'],
                 network.buses.loc['Såheim_132', 'y'])
    hydro_rjukan_xy = (saheim_xy[0] + 500, saheim_xy[1] + 200)  # slight offset
    if 'Hydro_Rjukan_Næringspark' not in network.buses.index:
        network.add("Bus", "Hydro_Rjukan_Næringspark", v_nom=132,
                    x=hydro_rjukan_xy[0], y=hydro_rjukan_xy[1])
        print("    Added bus: Hydro_Rjukan_Næringspark (132 kV)")

    # Såheim → Hydro Rjukan Næringspark: 132 kV line (1 km)
    if 'Saheim_Hydro_Rjukan_line' not in network.lines.index:
        r, x, s_nom = compute_line_impedance(132, 1000)
        network.add("Line", "Saheim_Hydro_Rjukan_line",
                    bus0="Såheim_132", bus1="Hydro_Rjukan_Næringspark",
                    r=r, x=x, s_nom=s_nom, length=1.0)
        print("    Added 132 kV line: Såheim → Hydro Rjukan Næringspark (1 km)")

    # Add Frøystul_132 bus
    froystul_xy = latlon_to_utm33(59.82469, 8.34610)
    if 'Frøystul_132' not in network.buses.index:
        network.add("Bus", "Frøystul_132", v_nom=132,
                    x=froystul_xy[0], y=froystul_xy[1])
        print("    Added bus: Frøystul_132")

    # Frøystul → Såheim: 132 kV line (15 km)
    if 'Froystul_Saheim_line' not in network.lines.index:
        r, x, s_nom = compute_line_impedance(132, 15000)
        network.add("Line", "Froystul_Saheim_line",
                    bus0="Frøystul_132", bus1="Såheim_132",
                    r=r, x=x, s_nom=s_nom, length=15.0)
        print("    Added 132 kV line: Frøystul → Såheim (15 km)")

    # Move Frøystul generator from Vemorktoppen_300 to Frøystul_132
    if 'HYDRO_Frøystul' in network.generators.index:
        network.generators.loc['HYDRO_Frøystul', 'bus'] = 'Frøystul_132'
        print("    Moved HYDRO_Frøystul: Vemorktoppen_300 → Frøystul_132")

    print("  Såheim/Frøystul area rebuilt")

    # ------------------------------------------------------------------
    # Mår switching station (132 kV)
    # ------------------------------------------------------------------
    # Mår is the main 132 kV switching station near Rjukan. All 132 kV
    # lines and local hydro generators connect here. Rjukan_132 only has
    # two 132 kV lines to Mår and the 420/132 transformer.
    # ------------------------------------------------------------------
    print("\n  Adding Mår switching station...")

    maar_xy = latlon_to_utm33(59.88402, 8.67789)
    if 'Mår_132' not in network.buses.index:
        network.add("Bus", "Mår_132", v_nom=132, x=maar_xy[0], y=maar_xy[1])
        print("    Added bus: Mår_132")

    # Reroute Såheim-Mår lines from Rjukan_132 to Mår_132
    for line_name in list(network.lines.index):
        bus0 = network.lines.loc[line_name, 'bus0']
        bus1 = network.lines.loc[line_name, 'bus1']
        if bus1 == 'Rjukan_132' and 'Mår' in line_name:
            network.lines.loc[line_name, 'bus1'] = 'Mår_132'
            print(f"    Rerouted {line_name}: Rjukan_132 → Mår_132")
        elif bus0 == 'Rjukan_132' and 'Mår' in line_name:
            network.lines.loc[line_name, 'bus0'] = 'Mår_132'
            print(f"    Rerouted {line_name}: Rjukan_132 → Mår_132")

    # Add 2× 132 kV lines: Mår → Rjukan (~0.15 km each)
    for i in [1, 2]:
        name = f"Maar_Rjukan_132_{i}"
        if name not in network.lines.index:
            r, x, s_nom = compute_line_impedance(132, 150)
            network.add("Line", name,
                        bus0="Mår_132", bus1="Rjukan_132",
                        r=r, x=x, s_nom=s_nom, length=0.15)
    print("    Added 2 × 132 kV lines: Mår → Rjukan (0.15 km)")

    # Move all hydro generators from Rjukan_132 to Mår_132
    rjukan_generators = [gen for gen in network.generators.index
                         if network.generators.loc[gen, 'bus'] == 'Rjukan_132']
    for gen in rjukan_generators:
        network.generators.loc[gen, 'bus'] = 'Mår_132'
        print(f"    Moved {gen}: Rjukan_132 → Mår_132")

    print("  Mår switching station added")

    # ------------------------------------------------------------------
    # Gromstul koblingsstasjon (132 kV switching station for datacenter)
    # ------------------------------------------------------------------
    # Built by Lede for datacenter at Gromstul, ~1 km from Rød.
    # Splits existing Hjartdøla-Rød line and adds connections to Rød
    # and Svelgfoss/Tinnesgata.
    # ------------------------------------------------------------------
    print("\n  Adding Gromstul koblingsstasjon (132 kV)...")

    gromstul_xy = latlon_to_utm33(59.27052, 9.53242)
    if 'Gromstul_132' not in network.buses.index:
        network.add("Bus", "Gromstul_132", x=gromstul_xy[0], y=gromstul_xy[1],
                     v_nom=132)
        print("    Added bus: Gromstul_132")

    # Hjartdøla - Rød line stays direct (not split through Gromstul).
    # Gromstul taps off via two short tee-off lines to Rød.
    # The NVE line "Hjartdøla - Rød" keeps its original endpoints.

    # Two tee-off lines from Rød to Gromstul (~1 km each)
    r132 = LINE_PARAMS[132]['r_per_km']
    x132 = LINE_PARAMS[132]['x_per_km']
    for i in [1, 2]:
        name = f"Rod_Gromstul_132_{i}"
        if name not in network.lines.index:
            network.add("Line", name,
                         bus0="Rød_132", bus1="Gromstul_132",
                         r=r132 * 1.0, x=x132 * 1.0,
                         s_nom=280, length=1.0)
    print("    Added 2 × 132 kV lines: Rød - Gromstul (1 km, tee-off)")

    # Remove old single tee-off line if it exists
    if 'Rod_Gromstul_132' in network.lines.index:
        network.remove("Line", "Rod_Gromstul_132")

    # Gromstul → Tinnesgata/Svelgfoss (~53.5 km)
    if 'Gromstul_Tinnesgata_132' not in network.lines.index:
        network.add("Line", "Gromstul_Tinnesgata_132",
                     bus0="Gromstul_132", bus1="TINNESGATA",
                     r=r132 * 53.5, x=x132 * 53.5,
                     s_nom=280, length=53.5)
        print("    Added 132 kV line: Gromstul - Tinnesgata (53.5 km)")

    print("  Gromstul: 1 new bus, 4 connections added")

    # Nordagutu - Tinnesgata 132 kV via Grønvollfoss (NVE data)
    # Grønvollfoss-Nordagutu ~30.2 km + Grønvollfoss-Svelgfoss ~11.9 km = 42.1 km
    if 'Nordagutu_Tinnesgata_132' not in network.lines.index:
        r_per_km = LINE_PARAMS[132]['r_per_km']
        x_per_km = LINE_PARAMS[132]['x_per_km']
        network.add("Line", "Nordagutu_Tinnesgata_132",
                     bus0="Nordagutu", bus1="TINNESGATA",
                     r=r_per_km * 42.1, x=x_per_km * 42.1,
                     s_nom=280, length=42.1)
        print("  Added 132 kV line: Nordagutu - Tinnesgata (42.1 km, via Grønvollfoss)")

    # Skollenborg external 132 kV connection via Grønvollfoss to Tinnesgata
    # NVE: Grønvollfoss-Svelgfoss ~11.9 km + Grønvollfoss-Skollenborg ~29.8 km
    if 'EXT_Skollenborg' not in network.buses.index:
        network.add("Bus", "EXT_Skollenborg", x=220000, y=6640000, v_nom=132)
        print("  Added bus: EXT_Skollenborg")
    else:
        # Override NVE coordinates to place outside Telemark boundary
        network.buses.loc['EXT_Skollenborg', 'x'] = 220000
        network.buses.loc['EXT_Skollenborg', 'y'] = 6640000
    if 'Tinnesgata_Skollenborg_132' not in network.lines.index:
        r_per_km = LINE_PARAMS[132]['r_per_km']
        x_per_km = LINE_PARAMS[132]['x_per_km']
        length_km = 41.7  # Svelgfoss-Grønvollfoss (11.9) + Grønvollfoss-Skollenborg (29.8)
        network.add("Line", "Tinnesgata_Skollenborg_132",
                     bus0="TINNESGATA", bus1="EXT_Skollenborg",
                     r=r_per_km * length_km, x=x_per_km * length_km,
                     s_nom=280, length=length_km)
        print("  Added 132 kV line: Tinnesgata - Skollenborg (41.7 km)")

    # Connect the two Eika 66 kV buses (same physical station)
    if 'Eika_internal' not in network.lines.index:
        network.add("Line", "Eika_internal",
                     bus0="EIKA_TRAFOSTASJON", bus1="Eika_66_kV",
                     r=0.001, x=0.01, s_nom=100, length=0.1)
        print("  Added internal connection: EIKA_TRAFOSTASJON - Eika_66_kV")

    # Eika - Lio 66 kV corridor via Kolltveit, Kviteseid, Osen, Åmdal
    # (OpenInfraMap + NVE verified)
    eika_lio_buses = {
        'Kolltveit_66': (135661.12, 6606240.40),
        'Kviteseid_66': (128229.14, 6605988.37),
        'Osen_66':      (112502.26, 6599601.63),
        'Åmdal_66':     (105518.19, 6601154.51),
    }
    for bus_name, (bx, by) in eika_lio_buses.items():
        if bus_name not in network.buses.index:
            network.add("Bus", bus_name, v_nom=66, x=bx, y=by)
            print(f"  Added bus: {bus_name}")

    r66 = LINE_PARAMS[66]['r_per_km']
    x66 = LINE_PARAMS[66]['x_per_km']
    s66 = LINE_PARAMS[66]['s_nom']

    eika_lio_segments = [
        ('Eika_Kolltveit_66',   'EIKA_TRAFOSTASJON', 'Kolltveit_66', 12),
        ('Kolltveit_Kviteseid_66', 'Kolltveit_66', 'Kviteseid_66', 10),
        ('Kviteseid_Osen_66',   'Kviteseid_66',   'Osen_66',       22),
        ('Osen_Amdal_66',       'Osen_66',        'Åmdal_66',       9),
        ('Amdal_Lio_66',        'Åmdal_66',       'LIO_66',        16),
    ]
    for name, bus0, bus1, length in eika_lio_segments:
        if name not in network.lines.index:
            network.add("Line", name,
                        bus0=bus0, bus1=bus1,
                        r=r66 * length, x=x66 * length,
                        s_nom=s66, length=length)
    print("  Added 66 kV corridor: Eika - Kolltveit - Kviteseid - Osen - Åmdal - Lio (69 km)")

    # Reassign hydro generators to correct stations on this corridor
    generator_moves = {
        'HYDRO_Åmdal':       'Åmdal_66',
        'HYDRO_Osen':        'Osen_66',
        'HYDRO_Skree':       'Åmdal_66',
        'HYDRO_Gausbu':      'Åmdal_66',
        'HYDRO_Flatlandsåi': 'Kviteseid_66',
        'HYDRO_Heiåi':       'Kviteseid_66',
        'HYDRO_Mærdalsåi':   'Kviteseid_66',
    }
    for gen_name, new_bus in generator_moves.items():
        if gen_name in network.generators.index:
            old_bus = network.generators.loc[gen_name, 'bus']
            network.generators.loc[gen_name, 'bus'] = new_bus
            print(f"    Moved {gen_name}: {old_bus} → {new_bus}")

    # Tokke - Flesaker 300 kV line (NVE data, 115 km, skipped during parsing)
    if 'Tokke_Flesaker_300' not in network.lines.index:
        r_per_km = LINE_PARAMS[300]['r_per_km']
        x_per_km = LINE_PARAMS[300]['x_per_km']
        network.add("Line", "Tokke_Flesaker_300",
                     bus0="Tokke", bus1="EXT_Flesaker",
                     r=r_per_km * 115, x=x_per_km * 115,
                     s_nom=1000, length=115)
        print("  Added 300 kV line: Tokke - Flesaker (115 km)")

    # Moflata - Århus underground cable (OpenInfraMap verified, ~3.6 km)
    if 'Moflata_Aarhus_cable' not in network.lines.index:
        network.add("Line", "Moflata_Aarhus_cable",
                     bus0="Moflata", bus1="Århus",
                     r=cable_r_per_km * 3.6, x=cable_x_per_km * 3.6,
                     s_nom=280, length=3.6)
        print("  Added manual cable: Moflata - Århus (underground)")

    # ------------------------------------------------------------------
    # Hauen-Klyve-Knardalstrand correction (OpenInfraMap verified)
    # ------------------------------------------------------------------
    # Both 132 kV lines run Hauen→Klyve→Knardalstrand in parallel.
    # 'Meen - Knardalstrand' incorrectly goes Hauen→Knardalstrand directly.
    # ------------------------------------------------------------------
    print("\n  Correcting Hauen-Klyve-Knardalstrand topology...")

    # Reroute 'Meen - Knardalstrand' from Knardalstrand_132 to Klyve
    if 'Meen - Knardalstrand' in network.lines.index:
        network.lines.loc['Meen - Knardalstrand', 'bus0'] = 'Klyve'
        print("    Rerouted Meen - Knardalstrand: Knardalstrand_132 → Klyve")

    # Add second parallel Klyve→Knardalstrand line
    if 'Klyve_Knardalstrand_2' not in network.lines.index:
        # Use same parameters as existing Knardalstrand - Klyve line
        ref = network.lines.loc['Knardalstrand - Klyve']
        network.add("Line", "Klyve_Knardalstrand_2",
                     bus0="Klyve", bus1="Knardalstrand_132",
                     r=ref['r'], x=ref['x'],
                     s_nom=ref['s_nom'], length=ref['length'])
        print("    Added parallel 132 kV line: Klyve - Knardalstrand (2)")

    # Build cleaned bus dataframe for generation assignment
    buses_df_active = get_active_buses_df_for_generation(buses_df, network)

    # ------------------------------------------------------------------
    # 7. Add hydro generators
    # ------------------------------------------------------------------
    print("\nAdding hydro generators...")
    gen_count = 0
    for _, plant in hydro_df.iterrows():
        bus, dist = find_nearest_bus(
            plant.get('x_utm'),
            plant.get('y_utm'),
            buses_df_active
            )
        
        if bus is None:
            continue
        station_keys = [k for k in bus_registry if k[0] == bus]
        if station_keys:
            pypsa_bus = bus_registry[min(station_keys, key=lambda k: k[1])]
        elif bus in network.buses.index:
            pypsa_bus = bus
        else:
            continue

        gen_name = f"HYDRO_{plant['name']}"
        if gen_name in network.generators.index:
            gen_name = f"{gen_name}_{plant.get('kommune', '')}"

        network.add("Generator", gen_name, bus=pypsa_bus,
             p_nom=plant['capacity_mw'], carrier="hydro",
             marginal_cost=12.5)
        gen_count += 1

    print(f"  {gen_count} hydro generators "
          f"({hydro_df['capacity_mw'].sum():.0f} MW)")
    
    # ------------------------------------------------------------------
    # 7B. Hardcoded hydro bus remapping
    # ------------------------------------------------------------------
    remap_count = 0

    # Remap hydro attached to problem buses through bus-level remap
    for gen_name in network.generators.index:
        if not gen_name.startswith("HYDRO_"):
            continue
        old_bus = network.generators.loc[gen_name, 'bus']
        if old_bus in BUS_REMAP:
            new_bus = BUS_REMAP[old_bus]
            if new_bus in network.buses.index:
                network.generators.loc[gen_name, 'bus'] = new_bus
                remap_count += 1

    # Explicit hydro remap by generator name
    for gen_name, new_bus in HYDRO_REMAP.items():
        if remap_generator_bus(network, gen_name, new_bus):
            remap_count += 1

    if remap_count > 0:
        print(f"  Remapped {remap_count} hydro generators to cleaned buses")

    # ------------------------------------------------------------------
    # 8. Add solar generators
    # ------------------------------------------------------------------
    if len(solar_df) > 0:
        print("\nAdding solar generators...")
        for _, plant in solar_df.iterrows():
            bus, dist = find_nearest_bus(
                plant.get('x_utm'),
                plant.get('y_utm'),
                buses_df_active
                )
            if bus is None:
                continue
            station_keys = [k for k in bus_registry if k[0] == bus]
            if station_keys:
                pypsa_bus = bus_registry[min(station_keys, key=lambda k: k[1])]
            elif bus in network.buses.index:
                pypsa_bus = bus
            else:
                continue
            network.add("Generator", f"SOLAR_{plant['name']}",
             bus=pypsa_bus, p_nom=plant['capacity_mw'],
             carrier="solar", marginal_cost=0.01)

        print(f"  {solar_df['capacity_mw'].sum():.0f} MW solar")
    
    # ------------------------------------------------------------------
    # 8B. Final bus cleanup before external grid
    # ------------------------------------------------------------------
    final_remove = [b for b in SAFE_REMOVE_BUSES if b in network.buses.index]
    if final_remove:
        remove_network_buses_and_components(network, final_remove)

    # Remove buses replaced via BUS_REMAP if any survived
    remapped_buses_present = [b for b in BUS_REMAP.keys() if b in network.buses.index]
    if remapped_buses_present:
        remove_network_buses_and_components(network, remapped_buses_present)

    # Remove any leftover UNNAMED bus
    if 'UNNAMED' in network.buses.index:
        remove_network_buses_and_components(network, ['UNNAMED'])
    
    # ------------------------------------------------------------------
    # 8C. Remove any remaining isolated buses before external grid
    # ------------------------------------------------------------------
    connected = (
        set(network.lines['bus0']) | set(network.lines['bus1']) |
        set(network.links['bus0']) | set(network.links['bus1'])
        )
    isolated_final = sorted(set(network.buses.index) - connected)

    if isolated_final:
        print(f"\nRemoving {len(isolated_final)} remaining isolated buses before external grid...")
        print("  " + ", ".join(isolated_final))
        remove_network_buses_and_components(network, isolated_final)
    
    # ------------------------------------------------------------------
    # 9. Add external grid connections
    # ------------------------------------------------------------------
    add_external_grid_connections(network, bus_registry)

    return network, buses_df, all_lines, bus_registry


# --------------------------------------------------------------------------
# NETWORK INSPECTION
# --------------------------------------------------------------------------

def inspect_network(network):
    """Print detailed topology summary."""
    print("\n" + "=" * 60)
    print("NETWORK TOPOLOGY SUMMARY")
    print("=" * 60)

    print("\n  Components:")
    print(f"    Buses:            {len(network.buses)}")
    print(f"    Lines:            {len(network.lines)}")
    print(f"    Transformers:     {len(network.links)}")
    print(f"    Generators:       {len(network.generators)}")

    # Buses by voltage level
    print("\n  Buses by voltage level:")
    for v, group in network.buses.groupby('v_nom'):
        print(f"    {int(v):>4d} kV: {len(group):3d} buses")

    # Lines summary
    print("\n  Lines:")
    total_km = network.lines['length'].sum()
    print(f"    Total length: {total_km:.0f} km")
    for s_nom in sorted(network.lines['s_nom'].unique(), reverse=True):
        group = network.lines[network.lines['s_nom'] == s_nom]
        # Determine voltage from s_nom
        v_label = {1500: '420 kV', 1000: '300 kV', 300: '145 kV',
                   280: '132 kV', 100: '66 kV'}.get(int(s_nom), f'{int(s_nom)} MVA')
        print(f"    {v_label:>10s}: {len(group):3d} lines, "
              f"{group['length'].sum():.0f} km")

    # Generation
    print("\n  Generation capacity:")
    for carrier, group in network.generators.groupby('carrier'):
        print(f"    {carrier:>8s}: {group['p_nom'].sum():8.1f} MW "
              f"({len(group)} units)")

    # Connectivity check
    connected = (set(network.lines['bus0']) | set(network.lines['bus1']) |
                 set(network.links['bus0']) | set(network.links['bus1']))
    isolated = set(network.buses.index) - connected
    if isolated:
        print(f"\n  ⚠ {len(isolated)} isolated buses (no connections):")
        for b in sorted(isolated):
            v = network.buses.loc[b, 'v_nom']
            print(f"      {b} ({int(v)} kV)")

    # Sub-networks (connected components)
    # Simple BFS to count connected components
    adj = {}
    for _, line in network.lines.iterrows():
        adj.setdefault(line['bus0'], set()).add(line['bus1'])
        adj.setdefault(line['bus1'], set()).add(line['bus0'])
    for _, trafo in network.links.iterrows():
        adj.setdefault(trafo['bus0'], set()).add(trafo['bus1'])
        adj.setdefault(trafo['bus1'], set()).add(trafo['bus0'])

    visited = set()
    components = []
    for bus in network.buses.index:
        if bus not in visited and bus in adj:
            # BFS
            component = set()
            queue = [bus]
            while queue:
                node = queue.pop(0)
                if node not in visited:
                    visited.add(node)
                    component.add(node)
                    for neighbor in adj.get(node, []):
                        if neighbor not in visited:
                            queue.append(neighbor)
            components.append(component)

    print(f"\n  Connected sub-networks: {len(components)}")
    for i, comp in enumerate(sorted(components, key=len, reverse=True)):
        voltages = set()
        for b in comp:
            if b in network.buses.index:
                voltages.add(int(network.buses.loc[b, 'v_nom']))
        print(f"    Sub-network {i+1}: {len(comp)} buses "
              f"(voltages: {sorted(voltages, reverse=True)})")

    if len(components) == 1 and len(isolated) == 0:
        print("\n  Topology status: OK - single connected network with no isolated buses")
    else:
        print("\n  Topology status: WARNING - cleanup still needed")
    
    # External boundary buses
    ext_buses = [b for b in network.buses.index if b.startswith('EXT_')]
    if ext_buses:
        print(f"\n  External boundary buses ({len(ext_buses)}):")
        for b in sorted(ext_buses):
            v = int(network.buses.loc[b, 'v_nom'])
            print(f"      {b} ({v} kV)")


def export_network(network, buses_df, output_dir="telemark_pypsa_export"):
    """Export the network to CSV files for later use."""
    os.makedirs(output_dir, exist_ok=True)
    network.export_to_csv_folder(output_dir)
    print(f"  Network exported to {output_dir}/")

    # Also export bus metadata (kommune assignments etc.)
    export_cols = ['bus_id', 'name', 'x_utm', 'y_utm', 'v_nom',
                   'kommune', 'kommune_nr', 'owner']
    available_cols = [c for c in export_cols if c in buses_df.columns]
    buses_df[available_cols].to_csv(
        os.path.join(output_dir, "bus_metadata.csv"), index=False)
    print(f"  Bus metadata exported to {output_dir}/bus_metadata.csv")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("TELEMARK POWER GRID - NETWORK TOPOLOGY")
    print("=" * 60)

    # --- Load data ---
    print("\n--- Loading data ---\n")

    print("Transformer stations:")
    stations = load_transformer_stations(TRANSFORMER_CSV)

    print("\nTransmission lines (420/300 kV):")
    transmission = load_lines_with_geometry(TRANSMISSION_CSV, TRANSMISSION_SHP)

    print("\nRegional lines (132/66 kV):")
    regional = load_lines_with_geometry(REGIONAL_CSV, REGIONAL_SHP)

    print("\nHydro power plants:")
    hydro = load_hydro_plants(HYDRO_CSV, HYDRO_SHP)

    print("\nSolar power plants:")
    solar = load_solar_plants(SOLAR_CSV, SOLAR_SHP,
                              include_planned=INCLUDE_SOLAR_PLANNED,
                              include_approved=INCLUDE_SOLAR_APPROVED)

    print("\nKommune boundaries:")
    kommuner = load_kommune_boundaries(KOMMUNE_CSV, KOMMUNE_SHP)

    # --- Build topology ---
    print("\n--- Creating buses ---")
    buses = create_buses(stations, kommuner)

    network, buses, all_lines, bus_registry = build_network(
        buses, transmission, regional, hydro, solar
    )

    # --- Inspect ---
    inspect_network(network)
    inspect_connected_components(network)

    # --- Export ---
    print("\n--- Exporting ---")
    export_network(network, buses,
                   output_dir=str(Path.home() / "Documents" / "MasterThesis" / "Telemark_Model" / "telemark_pypsa_export"))

    print("\n" + "=" * 60)
    print("NETWORK TOPOLOGY COMPLETE")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Review the topology (isolated buses, sub-networks)")
    print("  2. Decide on aggregation strategy")
    print("  3. Add external grid connections for power exchange")
    print("  4. Add loads from municipal consumption data")
    print("  5. Define generation scenarios (nuclear, solar, etc.)")
    print("  6. Run power flow / OPF")

    return network, buses, all_lines, bus_registry


if __name__ == "__main__":
    network, buses, all_lines, bus_registry = main()
    

# --------------------------------------------------------------------------
# GEOGRAPHIC PLOTTING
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


VOLTAGE_COLORS = {
    420: '#D32F2F',   # Red
    300: '#E65100',   # Orange
    145: '#7B1FA2',   # Purple
    132: '#1565C0',   # Blue
    66:  '#2E7D32',   # Green
}
VOLTAGE_WIDTHS = {420: 2.5, 300: 2.0, 145: 1.5, 132: 1.2, 66: 0.8}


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
        bus_latlon['EXT_Skollenborg'] = utm33_to_latlon(198000, 6617388)

    return bus_latlon


def get_line_voltage(network, line_name):
    """Determine voltage level from line s_nom."""
    s_nom = network.lines.loc[line_name, 's_nom']
    voltage_map = {1500: 420, 1000: 300, 300: 145, 280: 132, 100: 66}
    return voltage_map.get(int(s_nom), 132)


def plot_network_map(network, buses_df, hydro_csv_path, hydro_shp_path,
                     kommune_csv_path, kommune_shp_path):
    """Plot clean network maps using bus-to-bus connections."""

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
    fig, ax = plt.subplots(1, 1, figsize=(14, 16))
    ax.set_facecolor('#FAFAFA')

    # Kommune boundaries
    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'], color='#E8E8E8',
                edgecolor='#B0B0B0', linewidth=0.5, zorder=1)
        ax.text(np.mean(km['lons']), np.mean(km['lats']), km['name'],
                fontsize=6, ha='center', va='center', color='#888888',
                fontstyle='italic', zorder=2)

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
                        fontsize=5.5, fontweight='bold', color='#006064',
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
        'Herøy', 'Herøya_1', 'Herøya_2a', 'Herøya_2b', 'Herøya_3', 'Knardalstrand', 'Roligheten',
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
                        fontsize=6, fontweight='bold', color='#212121',
                        textcoords='offset points', xytext=(5, -6),
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                  edgecolor='none', alpha=0.8), zorder=7)

    # External bus markers (small triangles)
    for bus, (lat, lon) in bus_latlon.items():
        if bus.startswith('EXT_'):
            ax.plot(lon, lat, '^', color='#FF5722', markersize=4,
                    markeredgecolor='white', markeredgewidth=0.3,
                    alpha=0.6, zorder=5)

    ax.legend(handles=legend_elements, loc='lower left', fontsize=8,
              framealpha=0.95, edgecolor='#CCCCCC', title='Legend',
              title_fontsize=9)
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.set_title('Telemark Power Grid — Network Topology\n'
                 '420/300 kV transmission + 132/66 kV regional grid',
                 fontsize=13, fontweight='bold', pad=12)
    ax.tick_params(labelsize=8)
    ax.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig('telemark_grid_map.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    print("  Saved: telemark_grid_map.png")
    plt.show()

    # ========================
    # PLOT 2: Grenland zoom
    # ========================
    print("Plotting Grenland area zoom...")
    fig2, ax2 = plt.subplots(1, 1, figsize=(12, 10))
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
                             (p['lon'], p['lat']), fontsize=6, color='#006064',
                             textcoords='offset points', xytext=(5, 4), zorder=6)

    # All stations in area
    labeled_zoom = set()
    for bus, (lat, lon) in bus_latlon.items():
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            if bus.startswith('EXT_'):
                ax2.plot(lon, lat, '^', color='#FF5722', markersize=6,
                         markeredgecolor='white', markeredgewidth=0.4, zorder=5)
                ax2.annotate(bus.replace('EXT_', '(ext) '), (lon, lat),
                             fontsize=5.5, color='#FF5722',
                             textcoords='offset points', xytext=(5, -5),
                             zorder=7)
            else:
                ax2.plot(lon, lat, 's', color='#212121', markersize=6,
                         markeredgecolor='white', markeredgewidth=0.4, zorder=5)
                display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display_name not in labeled_zoom:
                    labeled_zoom.add(display_name)
                    ax2.annotate(display_name, (lon, lat),
                                 fontsize=6.5, fontweight='bold', color='#333333',
                                 textcoords='offset points', xytext=(5, -5),
                                 bbox=dict(boxstyle='round,pad=0.15',
                                           facecolor='white',
                                           edgecolor='#CCCCCC', alpha=0.85),
                                 zorder=7)

    ax2.set_xlim(lon_min, lon_max)
    ax2.set_ylim(lat_min, lat_max)
    ax2.set_xlabel('Longitude', fontsize=10)
    ax2.set_ylabel('Latitude', fontsize=10)
    ax2.set_title('Grenland Area — Detailed View\n'
                  'Porsgrunn / Skien / Bamble',
                  fontsize=13, fontweight='bold', pad=12)
    ax2.legend(handles=legend_elements, loc='upper right', fontsize=8,
               framealpha=0.95, edgecolor='#CCCCCC')
    ax2.tick_params(labelsize=8)
    ax2.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig('telemark_grid_grenland_zoom.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    print("  Saved: telemark_grid_grenland_zoom.png")
    plt.show()

    # ========================
    # PLOT 3: Herøya zoom
    # ========================
    print("Plotting Herøya area zoom...")
    fig3, ax3 = plt.subplots(1, 1, figsize=(10, 8))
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
        'Knardalstrand_Heroya2a_line_1', 'Knardalstrand_Heroya2a_line_2',
        'Knardalstrand_Heroya2b_line_1', 'Knardalstrand_Heroya2b_line_2',
        'Knardalstrand_Roligheten_cable', 'Roligheten_Heroya2a_cable',
        'Knardalstrand_Heroya1_cable', 'Heroy_Heroya1_cable',
        'Heroy_Heroya3_cable',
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
                         (p['lon'], p['lat']), fontsize=6, color='#006064',
                         textcoords='offset points', xytext=(5, 4), zorder=6)

    # All stations in area — label everything
    labeled_heroya = set()
    for bus, (lat, lon) in bus_latlon.items():
        if lat_min_h <= lat <= lat_max_h and lon_min_h <= lon <= lon_max_h:
            if bus.startswith('EXT_'):
                ax3.plot(lon, lat, '^', color='#FF5722', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                ax3.annotate(bus.replace('EXT_', '(ext) '), (lon, lat),
                             fontsize=6, color='#FF5722',
                             textcoords='offset points', xytext=(6, -6),
                             zorder=7)
            else:
                ax3.plot(lon, lat, 's', color='#212121', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display_name not in labeled_heroya:
                    labeled_heroya.add(display_name)
                    ax3.annotate(display_name, (lon, lat),
                                 fontsize=8, fontweight='bold', color='#212121',
                                 textcoords='offset points', xytext=(7, -7),
                                 bbox=dict(boxstyle='round,pad=0.2',
                                           facecolor='white',
                                           edgecolor='#AAAAAA', alpha=0.9),
                                 zorder=7)

    ax3.set_xlim(lon_min_h, lon_max_h)
    ax3.set_ylim(lat_min_h, lat_max_h)
    ax3.set_xlabel('Longitude', fontsize=10)
    ax3.set_ylabel('Latitude', fontsize=10)
    ax3.set_title('Herøya Area — Topology Detail\n'
                  'Knardalstrand / Roligheten / Herøya 1 / Herøya 2a,2b / Herøya 3 / Herøy',
                  fontsize=13, fontweight='bold', pad=12)
    ax3.legend(handles=legend_elements, loc='lower left', fontsize=8,
               framealpha=0.95, edgecolor='#CCCCCC')
    ax3.tick_params(labelsize=8)
    ax3.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig('telemark_grid_heroya_zoom.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    print("  Saved: telemark_grid_heroya_zoom.png")
    plt.show()

    # ========================
    # PLOT 4: Gromstul/Rød zoom
    # ========================
    print("Plotting Gromstul/Rød area zoom...")
    fig4, ax4 = plt.subplots(1, 1, figsize=(10, 8))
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
                         (p['lon'], p['lat']), fontsize=6, color='#006064',
                         textcoords='offset points', xytext=(5, 4), zorder=6)

    # All stations in area — label everything
    labeled_gromstul = set()
    for bus, (lat, lon) in bus_latlon.items():
        if lat_min_g <= lat <= lat_max_g and lon_min_g <= lon <= lon_max_g:
            if bus.startswith('EXT_'):
                ax4.plot(lon, lat, '^', color='#FF5722', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                ax4.annotate(bus.replace('EXT_', '(ext) '), (lon, lat),
                             fontsize=6, color='#FF5722',
                             textcoords='offset points', xytext=(6, -6),
                             zorder=7)
            else:
                ax4.plot(lon, lat, 's', color='#212121', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display_name not in labeled_gromstul:
                    labeled_gromstul.add(display_name)
                    ax4.annotate(display_name, (lon, lat),
                                 fontsize=8, fontweight='bold', color='#212121',
                                 textcoords='offset points', xytext=(7, -7),
                                 bbox=dict(boxstyle='round,pad=0.2',
                                           facecolor='white',
                                           edgecolor='#AAAAAA', alpha=0.9),
                                 zorder=7)

    ax4.set_xlim(lon_min_g, lon_max_g)
    ax4.set_ylim(lat_min_g, lat_max_g)
    ax4.set_xlabel('Longitude', fontsize=10)
    ax4.set_ylabel('Latitude', fontsize=10)
    ax4.set_title('Gromstul / Rød Area — Detail View\n'
                  'Gromstul koblingsstasjon and Rød transformer station',
                  fontsize=13, fontweight='bold', pad=12)
    ax4.legend(handles=legend_elements, loc='upper left', fontsize=8,
               framealpha=0.95, edgecolor='#CCCCCC')
    ax4.tick_params(labelsize=8)
    ax4.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig('telemark_grid_gromstul_zoom.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    print("  Saved: telemark_grid_gromstul_zoom.png")
    plt.show()

    # ========================
    # PLOT 5: Vemorktoppen/Rjukan zoom
    # ========================
    print("Plotting Vemorktoppen/Rjukan area zoom...")
    fig5, ax5 = plt.subplots(1, 1, figsize=(10, 8))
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
                         (p['lon'], p['lat']), fontsize=6, color='#006064',
                         textcoords='offset points', xytext=(5, 4), zorder=6)

    # All stations in area
    labeled_vemork = set()
    for bus, (lat, lon) in bus_latlon.items():
        if lat_min_v <= lat <= lat_max_v and lon_min_v <= lon <= lon_max_v:
            if bus.startswith('EXT_'):
                ax5.plot(lon, lat, '^', color='#FF5722', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                ax5.annotate(bus.replace('EXT_', '(ext) '), (lon, lat),
                             fontsize=6, color='#FF5722',
                             textcoords='offset points', xytext=(6, -6),
                             zorder=7)
            else:
                ax5.plot(lon, lat, 's', color='#212121', markersize=8,
                         markeredgecolor='white', markeredgewidth=0.5, zorder=5)
                display_name = re.sub(r'_(420|300|145|132|66)$', '', bus)
                if display_name not in labeled_vemork:
                    labeled_vemork.add(display_name)
                    ax5.annotate(display_name, (lon, lat),
                                 fontsize=8, fontweight='bold', color='#212121',
                                 textcoords='offset points', xytext=(7, -7),
                                 bbox=dict(boxstyle='round,pad=0.2',
                                           facecolor='white',
                                           edgecolor='#AAAAAA', alpha=0.9),
                                 zorder=7)

    ax5.set_xlim(lon_min_v, lon_max_v)
    ax5.set_ylim(lat_min_v, lat_max_v)
    ax5.set_xlabel('Longitude', fontsize=10)
    ax5.set_ylabel('Latitude', fontsize=10)
    ax5.set_title('Vemorktoppen / Rjukan Area — Detail View\n'
                  'Vemorktoppen switching station and Rjukan transformer station',
                  fontsize=13, fontweight='bold', pad=12)
    ax5.legend(handles=legend_elements, loc='upper left', fontsize=8,
               framealpha=0.95, edgecolor='#CCCCCC')
    ax5.tick_params(labelsize=8)
    ax5.set_aspect(1.8)
    plt.tight_layout()
    plt.savefig('telemark_grid_vemork_zoom.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    print("  Saved: telemark_grid_vemork_zoom.png")
    plt.show()


# --- Run the plots ---
plot_network_map(network, buses, HYDRO_CSV, HYDRO_SHP, KOMMUNE_CSV, KOMMUNE_SHP)




