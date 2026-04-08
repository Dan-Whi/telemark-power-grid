# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Load Assignment
======================================
Master Thesis Project

Load the network topology, assign loads from municipal
consumption data, and export the loaded network.

Input:  telemark_pypsa_export/ (from TelemarkNetworkTopology.py)
        data/consumption_norway.csv (hourly kWh per kommune per group)

Output: telemark_loaded_network/ (PyPSA network with loads)

Load distribution:
  - Industry in Porsgrunn  -> Herøya_1/2a/2b_132 (Herøya industrial area)
  - Industry in Bamble     -> split 50/50 RØNNINGEN + Brevik
  - Households & business  -> distributed across remaining buses in kommune

Author: Daniel James Whiting
Date: 2026
"""

import pypsa
import pandas as pd
import numpy as np
import math
import os
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

DATA_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model" / "data"
NETWORK_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model" / "telemark_pypsa_export"
OUTPUT_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model" / "telemark_loaded_network"

CONSUMPTION_FILE = DATA_DIR / "consumption_norway.csv"
BUS_METADATA_FILE = NETWORK_DIR / "bus_metadata.csv"
SPOT_PRICE_FILE   = DATA_DIR / "GUI_ENERGY_PRICES_202312312300-202412312300.csv"

# Telemark kommune numbers
TELEMARK_KOMMUNER = {
    4001: 'Porsgrunn',
    4003: 'Skien',
    4005: 'Notodden',
    4010: 'Siljan',
    4012: 'Bamble',
    4014: 'Kragerø',
    4016: 'Drangedal',
    4018: 'Nome',
    4020: 'Midt-Telemark',
    4022: 'Seljord',
    4024: 'Hjartdal',
    4026: 'Tinn',
    4028: 'Kviteseid',
    4030: 'Nissedal',
    4032: 'Fyresdal',
    4034: 'Tokke',
    4036: 'Vinje',
}

# Year to extract
YEAR = 2024

# Consumption group mapping (as they appear in the CSV)
GROUP_MAP = {
    'Private': 'households',
    'Business': 'business',
    'Industry': 'industry',
}

# 
# SPECIAL BUS ASSIGNMENTS
# 

# Industry loads that go to specific buses instead of being distributed
INDUSTRY_BUS_OVERRIDES = {
    4001: {  # Porsgrunn — distributed across Herøya/Roligheten island buses
        'buses': ['Herøya_3_300', 'Herøya_2a_132', 'Roligheten_132', 'Herøya_2b_132', 'Herøya_1_132'],
        'shares': [0.30, 0.20, 0.20, 0.15, 0.15],  # proportional to station size/capacity
    },
    4012: {  # Bamble
        'buses': ['RØNNINGEN_TRANSFORMATORSTASJON', 'Brevik'],
        'shares': [0.5, 0.5],
    },
}

KOMMUNE_BUS_OVERRIDES = {
    4028: ['Flatin'],                    # Kviteseid
    4030: ['SKRIMSDALEN', 'Einangsmoen'] # Nissedal
}

# Buses that should never receive loads (cable transition stations, pass-through)
NO_LOAD_BUSES = ['Herøy_300', 'Herøy_132']  # Cable transition station only

# --------------------------------------------------------------------------
# STEP 1: LOAD AND FILTER CONSUMPTION DATA
# --------------------------------------------------------------------------

def load_consumption_data():
    """
    Load the Norway consumption CSV, filter to Telemark and year 2024.
    Returns a DataFrame with columns:
        timestamp, kommune_nr, kommune, group, mw
    """
    print("=" * 60)
    print("LOADING CONSUMPTION DATA")
    print("=" * 60)

    print("\nReading consumption file (this may take a moment)...")
    # Read with optimized dtypes
    df = pd.read_csv(
        CONSUMPTION_FILE,
        usecols=['START_TIME', 'MUNICIPALITY_NUMBER', 'MUNICIPALITY',
                 'CONSUMPTION_GROUP', 'VOLUME_KWH'],
        dtype={
            'MUNICIPALITY_NUMBER': int,
            'MUNICIPALITY': str,
            'CONSUMPTION_GROUP': str,
            'VOLUME_KWH': float,
        },
        parse_dates=['START_TIME'],
    )
    print(f"  Total rows loaded: {len(df):,}")

    # Filter to Telemark kommuner
    telemark_nrs = list(TELEMARK_KOMMUNER.keys())
    df = df[df['MUNICIPALITY_NUMBER'].isin(telemark_nrs)].copy()
    print(f"  After Telemark filter: {len(df):,} rows")

    # Filter to year
    df['START_TIME'] = pd.to_datetime(df['START_TIME'], utc=True)
    df = df[df['START_TIME'].dt.year == YEAR].copy()
    print(f"  After year {YEAR} filter: {len(df):,} rows")

    # Rename and clean
    df = df.rename(columns={
        'START_TIME': 'timestamp',
        'MUNICIPALITY_NUMBER': 'kommune_nr',
        'MUNICIPALITY': 'kommune',
        'CONSUMPTION_GROUP': 'group',
        'VOLUME_KWH': 'kwh',
    })

    # Map group names
    df['group'] = df['group'].map(GROUP_MAP)
    if df['group'].isna().any():
        unknown = df[df['group'].isna()]['group'].unique()
        print(f"  WARNING: Unknown consumption groups: {unknown}")
        df = df.dropna(subset=['group'])

    # Convert kWh to MW (energy in 1 hour: kWh/1000 = MWh = MW for 1h)
    df['mw'] = df['kwh'] / 1000.0
    
    n_negative = (df['mw'] < 0).sum()
    if n_negative > 0:
        print(f"  Clipping {n_negative} negative hourly load values to zero")
        df.loc[df['mw'] < 0, 'mw'] = 0.0

    # Check timestamps
    n_hours = df['timestamp'].nunique()
    print(f"  Hours in dataset: {n_hours}")
    print(f"  Period: {df['timestamp'].min()} to {df['timestamp'].max()}")

    return df


def verify_consumption_data(df):
    """Print summary statistics for verification."""
    print("\n" + "=" * 60)
    print("CONSUMPTION DATA SUMMARY")
    print("=" * 60)

    # Annual totals per kommune
    print("\n  Annual consumption by kommune (GWh):")
    print(f"  {'Kommune':<20s} {'Households':>12s} {'Industry':>12s} {'Business':>12s} {'Total':>12s}")
    print("  " + "-" * 68)

    annual = df.groupby(['kommune_nr', 'kommune', 'group'])['mw'].sum().reset_index()
    annual['gwh'] = annual['mw'] / 1000.0  # MWh -> GWh (sum of hourly MW = MWh)

    pivot = annual.pivot_table(
        index=['kommune_nr', 'kommune'],
        columns='group',
        values='gwh',
        fill_value=0
    )

    total_all = 0
    for (knr, kname), row in pivot.iterrows():
        h = row.get('households', 0)
        i = row.get('industry', 0)
        b = row.get('business', 0)
        total = h + i + b
        total_all += total
        print(f"  {kname:<20s} {h:12.1f} {i:12.1f} {b:12.1f} {total:12.1f}")

    print("  " + "-" * 68)
    print(f"  {'TOTAL':<20s} {pivot.get('households', pd.Series([0])).sum():12.1f} "
          f"{pivot.get('industry', pd.Series([0])).sum():12.1f} "
          f"{pivot.get('business', pd.Series([0])).sum():12.1f} "
          f"{total_all:12.1f}")

    # Peak demand
    print("\n  Peak hourly demand (MW):")
    hourly_total = df.groupby('timestamp')['mw'].sum()
    print(f"    Peak:  {hourly_total.max():.1f} MW")
    print(f"    Min:   {hourly_total.min():.1f} MW")
    print(f"    Mean:  {hourly_total.mean():.1f} MW")

    return pivot


# --------------------------------------------------------------------------
# STEP 2: MAP LOADS TO BUSES
# --------------------------------------------------------------------------

def load_bus_kommune_mapping():
    """Load bus metadata to get kommune assignments."""
    meta = pd.read_csv(BUS_METADATA_FILE)
    # Only keep buses that have a kommune (not external buses)
    meta = meta[meta['kommune'].notna()].copy()
    print(f"\n  Bus-kommune mapping: {len(meta)} buses with kommune assignments")
    return meta


def create_load_assignment(df_consumption, bus_metadata, network):
    """
    Create the bus-level load time series.

    Returns a dict of DataFrames:
        {load_name: pd.Series of hourly MW values}
    """
    print("\n" + "=" * 60)
    print("ASSIGNING LOADS TO BUSES")
    print("=" * 60)

    timestamps = sorted(df_consumption['timestamp'].unique())
    timestamps = [pd.Timestamp(t).tz_localize(None) for t in timestamps]
    n_hours = len(timestamps)
    print(f"\n  Time series: {n_hours} hours")

    # Get all network bus names
    network_buses = set(network.buses.index)

    # Build kommune -> bus mapping
    # For each kommune, find which buses are in it
    kommune_buses = {}
    for knr, kname in TELEMARK_KOMMUNER.items():
        matching = bus_metadata[bus_metadata['kommune'] == kname]
        if len(matching) > 0:
            # Get the actual PyPSA bus names (may include voltage suffixes)
            bus_ids = matching['bus_id'].tolist()
            # Find which ones exist in the network (some may be isolated)
            valid_buses = []
            for bid in bus_ids:
                # Check exact match or voltage-suffixed versions
                if bid in network_buses:
                    valid_buses.append(bid)
                else:
                    # Check for voltage sub-buses
                    suffixed = [b for b in network_buses if b.startswith(bid + '_')]
                    # Prefer the lowest voltage (distribution-level)
                    if suffixed:
                        # Pick the lowest voltage sub-bus
                        best = min(suffixed,
                                   key=lambda b: network.buses.loc[b, 'v_nom'])
                        valid_buses.append(best)

            valid_buses = [b for b in valid_buses if b not in NO_LOAD_BUSES]
            kommune_buses[knr] = valid_buses

    # Report mapping
    print("\n  Kommune -> bus mapping:")
    for knr in sorted(kommune_buses.keys()):
        kname = TELEMARK_KOMMUNER[knr]
        buses = kommune_buses[knr]
        print(f"    {kname:<20s} ({knr}): {len(buses)} buses -> "
              f"{', '.join(buses[:5])}" +
              (f" + {len(buses)-5} more" if len(buses) > 5 else ""))

    # Create load time series
    loads = {}  # load_name -> pd.Series(timestamp -> MW)

    # Process each kommune and group
    for knr, kname in TELEMARK_KOMMUNER.items():
        if knr in KOMMUNE_BUS_OVERRIDES:
            buses = [b for b in KOMMUNE_BUS_OVERRIDES[knr] if b in network_buses]
        else:
            buses = kommune_buses.get(knr, [])
        
        if not buses:
            print(f"    WARNING: No buses for {kname} ({knr}) — load not assigned!")
            continue

        for group in ['households', 'industry', 'business']:
            # Get the hourly profile for this kommune + group
            mask = ((df_consumption['kommune_nr'] == knr) &
                    (df_consumption['group'] == group))
            profile = df_consumption[mask].set_index('timestamp')['mw'].sort_index()

            if len(profile) == 0:
                continue

            total_annual_gwh = profile.sum() / 1000
            peak_mw = profile.max()

            # Decide which buses get this load
            if (group == 'industry' and knr in INDUSTRY_BUS_OVERRIDES):
                # Special assignment for industrial loads
                override = INDUSTRY_BUS_OVERRIDES[knr]
                for bus, share in zip(override['buses'], override['shares']):
                    if bus in network_buses:
                        load_name = f"LOAD_{kname}_{group}_{bus}"
                        loads[load_name] = {
                            'bus': bus,
                            'profile': profile * share,
                        }
                    else:
                        # Try to find the bus with suffix
                        candidates = [b for b in network_buses
                                      if b.startswith(bus)]
                        if candidates:
                            bus_actual = candidates[0]
                            load_name = f"LOAD_{kname}_{group}_{bus_actual}"
                            loads[load_name] = {
                                'bus': bus_actual,
                                'profile': profile * share,
                            }
                        else:
                            print(f"    WARNING: Override bus '{bus}' not found!")
            else:
                # Distribute evenly across all buses in the kommune
                n_buses = len(buses)
                share = 1.0 / n_buses
                for bus in buses:
                    load_name = f"LOAD_{kname}_{group}_{bus}"
                    loads[load_name] = {
                        'bus': bus,
                        'profile': profile * share,
                    }

    # Summary
    print(f"\n  Total loads created: {len(loads)}")
    total_peak = sum(l['profile'].max() for l in loads.values())
    total_annual = sum(l['profile'].sum() / 1000 for l in loads.values())
    print(f"  Combined peak:  {total_peak:.1f} MW")
    print(f"  Combined annual: {total_annual:.1f} GWh")

    return loads, timestamps


# --------------------------------------------------------------------------
# STEP 3: ADD LOADS TO NETWORK
# --------------------------------------------------------------------------

def add_loads_to_network(network, loads, timestamps):
    """Add all load time series to the PyPSA network."""
    print("\n" + "=" * 60)
    print("ADDING LOADS TO NETWORK")
    print("=" * 60)

    # Update network snapshots to cover the full year
    network.set_snapshots(pd.DatetimeIndex(timestamps).tz_localize(None))
    print(f"\n  Snapshots set: {len(timestamps)} hours")
    print(f"  From: {timestamps[0]}")
    print(f"  To:   {timestamps[-1]}")

    # Add each load
    for load_name, load_data in loads.items():
        bus = load_data['bus']
        profile = load_data['profile'].copy()
        profile.index = profile.index.tz_localize(None)
        profile = profile.reindex(timestamps, fill_value=0)

        network.add("Load",
                     load_name,
                     bus=bus,
                     p_set=profile.values[0])  # static component

    # Now set the time-varying load profiles
    # Build the p_set DataFrame for all loads
    p_set = pd.DataFrame(index=timestamps)
    for load_name, load_data in loads.items():
        profile = load_data['profile'].copy()
        profile.index = profile.index.tz_localize(None)
        profile = profile.reindex(timestamps, fill_value=0)
        p_set[load_name] = profile.values

    network.loads_t.p_set = p_set
    print(f"  Added {len(loads)} loads with hourly profiles")

    # Summary by kommune
    print("\n  Load summary by bus (peak MW):")
    bus_peaks = {}
    for load_name, load_data in loads.items():
        bus = load_data['bus']
        peak = load_data['profile'].max()
        bus_peaks[bus] = bus_peaks.get(bus, 0) + peak

    for bus in sorted(bus_peaks, key=bus_peaks.get, reverse=True)[:15]:
        print(f"    {bus:<35s} {bus_peaks[bus]:8.1f} MW peak")

    return network


def apply_availability_profiles(network, timestamps):
    """Apply hourly availability profiles to hydro and solar generators."""
    print("\n  Applying availability profiles...")
    
    # Load profiles
    hydro_profile = np.loadtxt(DATA_DIR / "hydro_availability.txt")
    solar_profile = np.loadtxt(DATA_DIR / "solar_availability.txt")
    
    # Create DataFrames with correct index
    ts_index = pd.DatetimeIndex(timestamps)
    
    # Apply to hydro generators
    hydro_gens = network.generators[network.generators.carrier == 'hydro'].index
    hydro_pmax = pd.DataFrame(index=ts_index)
    for gen in hydro_gens:
        hydro_pmax[gen] = hydro_profile
    network.generators_t.p_max_pu = pd.concat(
        [network.generators_t.p_max_pu, hydro_pmax], axis=1)
    
    # Apply to solar generators
    solar_gens = network.generators[network.generators.carrier == 'solar'].index
    solar_pmax = pd.DataFrame(index=ts_index)
    for gen in solar_gens:
        solar_pmax[gen] = solar_profile
    network.generators_t.p_max_pu = pd.concat(
        [network.generators_t.p_max_pu, solar_pmax], axis=1)
    
    hydro_cap = network.generators.loc[hydro_gens, 'p_nom'].sum()
    solar_cap = network.generators.loc[solar_gens, 'p_nom'].sum()
    print(f"    Hydro: {len(hydro_gens)} generators, {hydro_cap:.0f} MW, "
          f"mean availability {hydro_profile.mean():.1%}")
    print(f"    Solar: {len(solar_gens)} generators, {solar_cap:.0f} MW, "
          f"mean availability {solar_profile.mean():.1%}")
    print(f"    Max hydro output: {hydro_cap * hydro_profile.mean():.0f} MW avg, "
          f"{hydro_cap * hydro_profile.mean() * 8784 / 1000:.0f} GWh/year")

# --------------------------------------------------------------------------
# STEP 4: ADD SPOT PRICES TO EXTERNAL GRID GENERATORS
# --------------------------------------------------------------------------

def add_spot_prices(network, timestamps):
    """
    Apply hourly NO2 day-ahead spot prices as time-varying marginal cost
    for all external_grid generators.  The LOPF will then import only when
    the spot price is below the cost of local generation, and export when
    it is profitable.
    """
    print("\n" + "=" * 60)
    print("ADDING SPOT PRICES TO EXTERNAL GRID")
    print("=" * 60)

    df = pd.read_csv(SPOT_PRICE_FILE)

    # Parse start time from the "DD/MM/YYYY HH:MM:SS (CET/CEST) - ..." range string
    df['timestamp'] = pd.to_datetime(
        df['MTU (CET/CEST)'].str.split(' - ').str[0].str.replace(r'\s*\(.*?\)', '', regex=True),
        format='%d/%m/%Y %H:%M:%S'
    )
    df = df.set_index('timestamp').sort_index()
    df = df[~df.index.duplicated(keep='first')]  # remove DST duplicate hour
    price_series = df['Day-ahead Price (EUR/MWh)'].astype(float)

    ts_index = pd.DatetimeIndex(timestamps)
    price_series = price_series.reindex(ts_index)

    missing = price_series.isna().sum()
    if missing > 0:
        print(f"  Warning: {missing} hours missing in price data — forward-filling")
        price_series = price_series.ffill().bfill()

    ext_gens = network.generators[network.generators.carrier == 'external_grid'].index
    mc = pd.DataFrame(index=ts_index)
    for gen in ext_gens:
        mc[gen] = price_series.values

    if network.generators_t.marginal_cost.empty:
        network.generators_t.marginal_cost = mc
    else:
        network.generators_t.marginal_cost = pd.concat(
            [network.generators_t.marginal_cost, mc], axis=1)

    print(f"  {len(ext_gens)} external grid generators assigned hourly spot prices")
    print(f"  Price range: {price_series.min():.2f} – {price_series.max():.2f} EUR/MWh")
    print(f"  Annual average: {price_series.mean():.2f} EUR/MWh")


# --------------------------------------------------------------------------
# EXPORT
# --------------------------------------------------------------------------

def export_loaded_network(network, output_dir=OUTPUT_DIR):
    """Export the network with loads including time series."""
    os.makedirs(output_dir, exist_ok=True)
    network.export_to_csv_folder(str(output_dir))
    
    # Also export the time-varying load profiles
    if not network.loads_t.p_set.empty:
        network.loads_t.p_set.to_csv(
            os.path.join(str(output_dir), "loads-p_set.csv"))
        print(f"  Load profiles exported ({len(network.loads_t.p_set)} hours x "
              f"{len(network.loads_t.p_set.columns)} loads)")
    
    print(f"  Loaded network exported to {output_dir}/")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("TELEMARK POWER GRID - LOAD ASSIGNMENT")
    print("=" * 60)

    # --- Load the network ---
    print("\nLoading network topology...")
    network = pypsa.Network()
    network.import_from_csv_folder(NETWORK_DIR)
    print(f"  Loaded: {len(network.buses)} buses, {len(network.lines)} lines, "
          f"{len(network.generators)} generators")

    # --- Load consumption data ---
    df = load_consumption_data()
    pivot = verify_consumption_data(df)

    # --- Load bus metadata ---
    print("\n--- Bus-kommune mapping ---")
    bus_meta = load_bus_kommune_mapping()

    # --- Create load assignments ---
    loads, timestamps = create_load_assignment(df, bus_meta, network)

    # --- Add to network ---
    network = add_loads_to_network(network, loads, timestamps)
    
    # --- Apply availability profiles ---
    apply_availability_profiles(network, timestamps)

    # --- Apply hourly spot prices to external grid ---
    add_spot_prices(network, timestamps)

    # --- Export base case ---
    print("\n--- Exporting base case ---")
    export_loaded_network(network)

    print("\n" + "=" * 60)
    print("BASE CASE LOAD ASSIGNMENT COMPLETE")
    print("=" * 60)
    print(f"\n  Network: {len(network.buses)} buses, {len(network.loads)} loads")
    print(f"  Snapshots: {len(network.snapshots)} hours")
    print(f"  Total annual demand: {pivot.sum().sum():.1f} GWh")

    return network, df, loads, timestamps


def export_interactive_maps(network):
    """Export interactive pydeck maps (overview + detail) as HTML files."""
    try:
        import pydeck  # noqa: F401
    except ImportError:
        print("  pydeck not installed — skipping interactive maps")
        return

    # Convert UTM33 bus coordinates to WGS84 lat/lon for pydeck
    for bus in network.buses.index:
        x, y = network.buses.loc[bus, 'x'], network.buses.loc[bus, 'y']
        if x != 0 and y != 0:
            a = 6378137.0; f = 1/298.257223563; k0 = 0.9996
            e = math.sqrt(2*f - f*f)
            e1 = (1 - math.sqrt(1 - e*e)) / (1 + math.sqrt(1 - e*e))
            M = y / k0
            mu = M / (a * (1 - e*e/4 - 3*e**4/64 - 5*e**6/256))
            phi1 = (mu + (3*e1/2 - 27*e1**3/32)*math.sin(2*mu)
                    + (21*e1**2/16 - 55*e1**4/32)*math.sin(4*mu)
                    + (151*e1**3/96)*math.sin(6*mu))
            N1 = a / math.sqrt(1 - e*e*math.sin(phi1)**2)
            T1 = math.tan(phi1)**2
            C1 = (e*e/(1-e*e)) * math.cos(phi1)**2
            R1 = a*(1-e*e) / (1 - e*e*math.sin(phi1)**2)**1.5
            D = (x - 500000) / (N1*k0)
            lat = phi1 - (N1*math.tan(phi1)/R1)*(D*D/2
                    - (5+3*T1+10*C1-4*C1*C1-9*(e*e/(1-e*e)))*D**4/24)
            lon = (D - (1+2*T1+C1)*D**3/6
                    + (5-2*C1+28*T1-3*C1*C1+8*(e*e/(1-e*e))+24*T1*T1)*D**5/120
                  ) / math.cos(phi1)
            network.buses.loc[bus, 'x'] = math.degrees(lon) + 15
            network.buses.loc[bus, 'y'] = math.degrees(lat)

    out_dir = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
    print("\n--- Exporting interactive maps ---")

    m_overview = network.explore(bus_size=0.6, line_width=0.4, link_width=0.4)
    m_overview.to_html(str(out_dir / "telemark_interactive_overview.html"))
    print("  Saved: telemark_interactive_overview.html")

    m_detail = network.explore(bus_size=0.2, line_width=0.075, link_width=0.1)
    m_detail.to_html(str(out_dir / "telemark_interactive_detail.html"))
    print("  Saved: telemark_interactive_detail.html")


if __name__ == "__main__":
    network, consumption_df, loads, timestamps = main()
    export_interactive_maps(network)