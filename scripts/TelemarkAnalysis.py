# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Analysis
===============================
Master Thesis Project

Run linear OPF on all scenarios and produce comparative analysis.

Analyses:
  1. Optimal dispatch (generator output per hour)
  2. Line loading (utilization, overloads, congestion hours)
  3. Import/export balance (external grid dependency)
  4. Bottleneck identification (most constrained lines)
  5. Scenario comparison (side-by-side metrics)

Input:  scenarios/ (from TelemarkScenarios.py)
Output: results/ (CSV tables + plots)

Author: Daniel James Whiting
Date: 2026
"""

import pypsa
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
SCENARIOS_DIR = BASE_DIR / "scenarios"
RESULTS_DIR = BASE_DIR / "results"

SCENARIO_NAMES = {
    '1_base': 'Base case',
    '2_increased_demand': 'Increased demand',
    '3_colocated_smr': 'Co-located SMRs',
    '4_large_nuclear': 'Large nuclear',
}


def prompt_grid_choice():
    """Ask the user whether to run on the current or future grid."""
    while True:
        ans = input("\nSelect grid  [c]urrent / [f]uture (default c): "
                    ).strip().lower()
        if ans in ('', 'c', 'current'):
            return 'current'
        if ans in ('f', 'future'):
            return 'future'
        print("  Please enter 'c' or 'f'.")


# --------------------------------------------------------------------------
# LOAD SCENARIOS
# --------------------------------------------------------------------------

def load_scenario(name):
    """Load a scenario network from its export folder."""
    path = SCENARIOS_DIR / name
    n = pypsa.Network()
    n.import_from_csv_folder(str(path))
    return n


def load_all_scenarios():
    """Load all scenario networks."""
    print("Loading scenarios...")
    scenarios = {}
    for key in SCENARIO_NAMES:
        path = SCENARIOS_DIR / key
        if path.exists():
            scenarios[key] = load_scenario(key)
            n = scenarios[key]
            print(f"  {SCENARIO_NAMES[key]:25s}: {len(n.buses)} buses, "
                  f"{len(n.loads)} loads, {len(n.generators)} generators")
        else:
            print(f"  WARNING: {key} not found at {path}")
    return scenarios


# --------------------------------------------------------------------------
# RUN LINEAR OPF
# --------------------------------------------------------------------------

def add_load_shedding(network, p_nom=1e4, marginal_cost=1e4):
    """
    Add very expensive fallback generation at every bus.
    If used, it indicates unmet load due to bottlenecks or insufficient supply.
    """
    for bus in network.buses.index:
        name = f"SHED_{bus}"
        if name not in network.generators.index:
            network.add(
                "Generator",
                name,
                bus=bus,
                p_nom=p_nom,
                carrier="load_shedding",
                marginal_cost=marginal_cost
            )

def run_lopf(network, scenario_name):
    
    """
    Run linear optimal power flow for all snapshots.
    Minimizes total generation cost while respecting line limits.
    """
    
    print(f"\n  Running OPF for '{SCENARIO_NAMES.get(scenario_name, scenario_name)}'...")
    

    # Ensure transformer links are bidirectional
    if len(network.links) > 0:
        network.links['p_min_pu'] = -1
        
    connected = (set(network.lines['bus0']) | set(network.lines['bus1']) |
             set(network.links['bus0']) | set(network.links['bus1']))
    isolated = set(network.buses.index) - connected
    if isolated:
        print(f"    ERROR: Found isolated buses in cleaned model: {sorted(isolated)}")
        return False

    # Connectivity check: all buses must be reachable from one starting bus
    adj = {}
    for _, line in network.lines.iterrows():
        b0, b1 = line['bus0'], line['bus1']
        adj.setdefault(b0, set()).add(b1)
        adj.setdefault(b1, set()).add(b0)

    for _, link in network.links.iterrows():
        b0, b1 = link['bus0'], link['bus1']
        adj.setdefault(b0, set()).add(b1)
        adj.setdefault(b1, set()).add(b0)

    start_bus = network.buses.index[0]
    visited = set()
    stack = [start_bus]

    while stack:
        b = stack.pop()
        if b in visited:
            continue
        visited.add(b)
        stack.extend(adj.get(b, []))

    if len(visited) != len(network.buses):
        missing = sorted(set(network.buses.index) - visited)
        print(f"    ERROR: Network not fully connected. Reachable: {len(visited)} / {len(network.buses)}")
        print(f"    Unreachable buses: {missing}")
        return False

    # Ensure all generators have a marginal cost
    if 'marginal_cost' not in network.generators.columns:
        network.generators['marginal_cost'] = 0
    network.generators.loc[
        network.generators['marginal_cost'].isna(), 'marginal_cost'] = 0
    
    add_load_shedding(network)
    
    try:
        status = network.optimize(solver_name='highs')
        if status[0] == 'ok':
            print(f"    Converged! Objective: {network.objective:,.0f}")
            return True
        else:
            print(f"    WARNING: Solver status = {status}")
            return False
    except Exception as e:
        print(f"    ERROR: {e}")
        return False
    
    shed_gens = [g for g in network.generators.index if g.startswith("SHED_")]
    shed = network.generators_t.p[shed_gens]
    total_shed_mwh = shed.sum().sum()

    if total_shed_mwh > 1e-3:
        print(f"    Load shedding used: {total_shed_mwh / 1000:.2f} GWh")
        shed_totals = shed.sum().sort_values(ascending=False)
        print("    Top shedding buses:")
        print(shed_totals[shed_totals > 1e-3].head(15))
    else:
        print("    No load shedding used")


# --------------------------------------------------------------------------
# ANALYSIS 1: DISPATCH SUMMARY
# --------------------------------------------------------------------------

def analyze_dispatch(network, scenario_name):
    """Analyze generator dispatch patterns."""
    print(f"\n  Dispatch analysis — {SCENARIO_NAMES.get(scenario_name, scenario_name)}")

    gen_p = network.generators_t.p  # hourly generation (MW)

    # Group by carrier
    carriers = network.generators['carrier']
    dispatch_by_carrier = pd.DataFrame()
    for carrier in carriers.unique():
        gens = carriers[carriers == carrier].index
        cols_in_p = [g for g in gens if g in gen_p.columns]
        if cols_in_p:
            dispatch_by_carrier[carrier] = gen_p[cols_in_p].sum(axis=1)
        else:
            dispatch_by_carrier[carrier] = 0

    # Annual totals (GWh)
    annual = dispatch_by_carrier.sum() / 1000
    peaks = dispatch_by_carrier.max()

    print(f"    {'Carrier':<20s} {'Annual GWh':>12s} {'Peak MW':>10s} {'Avg MW':>10s}")
    print("    " + "-" * 52)
    for carrier in sorted(annual.index):
        avg = dispatch_by_carrier[carrier].mean()
        print(f"    {carrier:<20s} {annual[carrier]:12.1f} {peaks[carrier]:10.1f} {avg:10.1f}")
    print("    " + "-" * 52)
    print(f"    {'TOTAL':<20s} {annual.sum():12.1f} {dispatch_by_carrier.sum(axis=1).max():10.1f}")

    return dispatch_by_carrier


# --------------------------------------------------------------------------
# ANALYSIS 2: LINE LOADING
# --------------------------------------------------------------------------

def analyze_line_loading(network, scenario_name):
    """Analyze line utilization and congestion."""
    print(f"\n  Line loading — {SCENARIO_NAMES.get(scenario_name, scenario_name)}")

    line_p = network.lines_t.p0  # power flow on each line (MW)
    s_nom = network.lines['s_nom']

    # Loading as % of thermal limit
    loading = line_p.abs().div(s_nom, axis=1) * 100  # percent

    # Statistics per line
    line_stats = pd.DataFrame({
        'voltage_kv': network.lines['s_nom'].map(
            {1500: 420, 1000: 300, 300: 145, 280: 132, 100: 66}),
        's_nom_mw': s_nom,
        'max_loading_pct': loading.max(),
        'mean_loading_pct': loading.mean(),
        'hours_above_80pct': (loading > 80).sum(),
        'hours_above_100pct': (loading > 100).sum(),
        'peak_flow_mw': line_p.abs().max(),
    })

    # Summary
    n_congested = (line_stats['hours_above_100pct'] > 0).sum()
    n_stressed = (line_stats['hours_above_80pct'] > 0).sum()
    print(f"    Lines overloaded (>100%):  {n_congested} / {len(line_stats)}")
    print(f"    Lines stressed (>80%):     {n_stressed} / {len(line_stats)}")

    # Top 10 most loaded lines
    top = line_stats.nlargest(10, 'max_loading_pct')
    print("\n    Top 10 most loaded lines:")
    print(f"    {'Line':<40s} {'kV':>4s} {'Max%':>6s} {'Avg%':>6s} {'>80%h':>6s} {'>100%h':>7s}")
    print("    " + "-" * 69)
    for name, row in top.iterrows():
        v = int(row['voltage_kv']) if pd.notna(row['voltage_kv']) else 0
        print(f"    {name[:40]:<40s} {v:>4d} {row['max_loading_pct']:6.1f} "
              f"{row['mean_loading_pct']:6.1f} {int(row['hours_above_80pct']):6d} "
              f"{int(row['hours_above_100pct']):7d}")

    return line_stats, loading


# --------------------------------------------------------------------------
# ANALYSIS 3: IMPORT/EXPORT BALANCE
# --------------------------------------------------------------------------

def analyze_import_export(network, scenario_name):
    """Analyze external grid dependency (import/export)."""
    print(f"\n  Import/export — {SCENARIO_NAMES.get(scenario_name, scenario_name)}")

    gen_p = network.generators_t.p
    ext_gens = network.generators[
        network.generators['carrier'] == 'external_grid'].index
    ext_cols = [g for g in ext_gens if g in gen_p.columns]

    if not ext_cols:
        print("    No external grid generators found!")
        return None

    ext_flow = gen_p[ext_cols].sum(axis=1)  # positive = import, negative = export

    import_mw = ext_flow.clip(lower=0)
    export_mw = ext_flow.clip(upper=0).abs()

    import_gwh = import_mw.sum() / 1000
    export_gwh = export_mw.sum() / 1000
    net_gwh = import_gwh - export_gwh

    total_demand = network.loads_t.p_set.sum(axis=1).sum() / 1000
    import_share = import_gwh / total_demand * 100 if total_demand > 0 else 0

    print(f"    Total import:  {import_gwh:8.1f} GWh  (peak: {import_mw.max():.0f} MW)")
    print(f"    Total export:  {export_gwh:8.1f} GWh  (peak: {export_mw.max():.0f} MW)")
    print(f"    Net import:    {net_gwh:8.1f} GWh")
    print(f"    Import share:  {import_share:8.1f}% of demand")

    return {
        'import_gwh': import_gwh,
        'export_gwh': export_gwh,
        'net_gwh': net_gwh,
        'import_share_pct': import_share,
        'peak_import_mw': import_mw.max(),
        'peak_export_mw': export_mw.max(),
        'timeseries': ext_flow,
    }


# --------------------------------------------------------------------------
# ANALYSIS 4: BOTTLENECK IDENTIFICATION
# --------------------------------------------------------------------------

def identify_bottlenecks(line_stats, scenario_name, threshold_pct=80):
    """Identify lines that constrain the system."""
    print(f"\n  Bottlenecks (>{threshold_pct}% loading) — "
          f"{SCENARIO_NAMES.get(scenario_name, scenario_name)}")

    bottlenecks = line_stats[
        line_stats['hours_above_80pct'] > 0
    ].sort_values('hours_above_100pct', ascending=False)

    if len(bottlenecks) == 0:
        print("    No bottlenecks found!")
        return bottlenecks

    print(f"    {len(bottlenecks)} constrained lines:")
    print(f"    {'Line':<40s} {'Capacity':>8s} {'Peak':>8s} {'Overload hrs':>12s}")
    print("    " + "-" * 68)
    for name, row in bottlenecks.iterrows():
        print(f"    {name[:40]:<40s} {row['s_nom_mw']:8.0f} MW "
              f"{row['peak_flow_mw']:8.0f} MW {int(row['hours_above_100pct']):12d}")

    return bottlenecks


# --------------------------------------------------------------------------
# HOURLY RESULTS EXPORT
# --------------------------------------------------------------------------

# for scenario_name

# Define Grenland area buses (industrial core)
GRENLAND_BUSES = [
    'Herøya_3_300', 'Herøya_3_132', 'Herøy_300', 'Herøy_132',
    'Herøya_1_132', 'Herøya_2_132', 'Herøya_4_132',
    'Knardalstrand_132', 'Roligheten_132',
    'Porsgrunn_132', 'Porsgrunn_300',
    'Grenland_132', 'Grenland_420', 'Rød_132', 'Rød_300', 'Rød_420', 'Gromstul_132',
    'Bamble', 'Brevik', 'Brevik_24kV', 'Langesund', 'Myrene',
    'RØNNINGEN_TRANSFORMATORSTASJON',
]


def extract_hourly_results(network, scenario_name):
    """Extract hourly dispatch results from a solved network."""
    snapshots = network.snapshots

    # Generator dispatch by carrier
    gen_p = network.generators_t.p
    carriers = network.generators.carrier

    hydro_gens = carriers[carriers == 'hydro'].index
    solar_gens = carriers[carriers == 'solar'].index
    nuclear_gens = carriers[carriers == 'nuclear'].index
    ext_gens = carriers[carriers == 'external_grid'].index
    shed_gens = carriers[carriers == 'load_shedding'].index

    hydro_mw = gen_p[hydro_gens].sum(axis=1) if len(hydro_gens) > 0 else pd.Series(0, index=snapshots)
    solar_mw = gen_p[solar_gens].sum(axis=1) if len(solar_gens) > 0 else pd.Series(0, index=snapshots)
    nuclear_mw = gen_p[nuclear_gens].sum(axis=1) if len(nuclear_gens) > 0 else pd.Series(0, index=snapshots)
    ext_mw = gen_p[ext_gens].sum(axis=1) if len(ext_gens) > 0 else pd.Series(0, index=snapshots)
    shed_mw = gen_p[shed_gens].sum(axis=1) if len(shed_gens) > 0 else pd.Series(0, index=snapshots)

    # Total demand
    if not network.loads_t.p_set.empty:
        total_demand = network.loads_t.p_set.sum(axis=1)
    else:
        total_demand = network.loads.p_set.sum() * pd.Series(1, index=snapshots)

    # Import/export separation
    import_mw = ext_mw.clip(lower=0)
    export_mw = (-ext_mw).clip(lower=0)

    # Grenland area balance
    grenland_buses_active = [b for b in GRENLAND_BUSES if b in network.buses.index]
    grenland_loads = network.loads[network.loads.bus.isin(grenland_buses_active)]
    grenland_gens = network.generators[network.generators.bus.isin(grenland_buses_active)]

    if not network.loads_t.p_set.empty and len(grenland_loads) > 0:
        gl_cols = [c for c in grenland_loads.index if c in network.loads_t.p_set.columns]
        grenland_demand = network.loads_t.p_set[gl_cols].sum(axis=1) if gl_cols else pd.Series(0, index=snapshots)
    else:
        grenland_demand = pd.Series(0, index=snapshots)

    if len(grenland_gens) > 0:
        gg_cols = [c for c in grenland_gens.index if c in gen_p.columns]
        grenland_gen = gen_p[gg_cols].sum(axis=1) if gg_cols else pd.Series(0, index=snapshots)
    else:
        grenland_gen = pd.Series(0, index=snapshots)

    df = pd.DataFrame({
        'timestamp': snapshots,
        'total_demand_mw': total_demand.values,
        'hydro_mw': hydro_mw.values,
        'nuclear_mw': nuclear_mw.values,
        'solar_mw': solar_mw.values,
        'import_mw': import_mw.values,
        'export_mw': export_mw.values,
        'net_external_mw': ext_mw.values,
        'load_shedding_mw': shed_mw.values,
        'grenland_demand_mw': grenland_demand.values,
        'grenland_local_gen_mw': grenland_gen.values,
    })
    return df


def export_hourly_results(results_dict, output_dir):
    """Export hourly results CSVs for each scenario."""
    print("\n  Exporting hourly results...")
    for scenario_name, df in results_dict.items():
        filename = f"hourly_{scenario_name}.csv"
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False, float_format='%.1f')
        size_mb = os.path.getsize(filepath) / 1e6
        print(f"    {filename}: {len(df)} rows, {size_mb:.1f} MB")

def export_line_flows(scenarios, output_dir):
    """Export lines_t.p0 (hourly line flows) per scenario.
    
    Also exports network_static.csv (bus coords + line definitions)
    so plots can be made without loading PyPSA networks.
    
    File sizes: ~5 MB per scenario, ~20 MB total. Fine for GitHub.
    """
    print("\n  Exporting line flow data...")
 
    # --- Export static network info (once, from any scenario) ---
    ref_network = list(scenarios.values())[0]
 
    # Bus coordinates
    bus_rows = []
    for bus in ref_network.buses.index:
        bus_rows.append({
            'bus': bus,
            'x_utm': ref_network.buses.loc[bus, 'x'],
            'y_utm': ref_network.buses.loc[bus, 'y'],
            'v_nom': ref_network.buses.loc[bus, 'v_nom'],
        })
    pd.DataFrame(bus_rows).to_csv(
        os.path.join(output_dir, 'network_buses.csv'), index=False)
 
    # Line definitions
    line_rows = []
    for line in ref_network.lines.index:
        line_rows.append({
            'line': line,
            'bus0': ref_network.lines.loc[line, 'bus0'],
            'bus1': ref_network.lines.loc[line, 'bus1'],
            's_nom': ref_network.lines.loc[line, 's_nom'],
        })
    pd.DataFrame(line_rows).to_csv(
        os.path.join(output_dir, 'network_lines.csv'), index=False)
 
    # Link definitions
    link_rows = []
    for link in ref_network.links.index:
        link_rows.append({
            'link': link,
            'bus0': ref_network.links.loc[link, 'bus0'],
            'bus1': ref_network.links.loc[link, 'bus1'],
            'p_nom': ref_network.links.loc[link, 'p_nom'],
        })
    pd.DataFrame(link_rows).to_csv(
        os.path.join(output_dir, 'network_links.csv'), index=False)
 
    print(f"    network_buses.csv: {len(bus_rows)} buses")
    print(f"    network_lines.csv: {len(line_rows)} lines")
    print(f"    network_links.csv: {len(link_rows)} links")
 
    # --- Export hourly line flows per scenario ---
    for scenario_name, network in scenarios.items():
        if network.lines_t.p0.empty:
            print(f"    {scenario_name}: No line flow data (OPF not solved?)")
            continue
 
        filename = f"line_flows_{scenario_name}.csv"
        filepath = os.path.join(output_dir, filename)
        network.lines_t.p0.to_csv(filepath, float_format='%.2f')
        size_mb = os.path.getsize(filepath) / 1e6
        print(f"    {filename}: {size_mb:.1f} MB")
 
    print("  Done!")

# --------------------------------------------------------------------------
# SUMMARY TABLE
# --------------------------------------------------------------------------

def create_summary_table(dispatch_results, loading_results, ie_results, scenarios):
    """Create a comprehensive scenario comparison table."""
    print("\n" + "=" * 60)
    print("SCENARIO COMPARISON SUMMARY")
    print("=" * 60)

    rows = []
    for key in SCENARIO_NAMES:
        if key not in scenarios:
            continue
        n = scenarios[key]
        disp = dispatch_results.get(key, pd.DataFrame())
        ls = loading_results.get(key, (pd.DataFrame(), None))[0]
        ie = ie_results.get(key, {})

        total_load = n.loads_t.p_set.sum(axis=1)
        nuclear_gen = disp.get('nuclear', pd.Series([0])).sum() / 1000

        row = {
            'Scenario': SCENARIO_NAMES[key],
            'Peak demand (MW)': total_load.max(),
            'Annual demand (GWh)': total_load.sum() / 1000,
            'Hydro generation (GWh)': disp.get('hydro', pd.Series([0])).sum() / 1000,
            'Nuclear generation (GWh)': nuclear_gen,
            'Import (GWh)': ie.get('import_gwh', 0),
            'Export (GWh)': ie.get('export_gwh', 0),
            'Import share (%)': ie.get('import_share_pct', 0),
            'Lines overloaded': (ls['hours_above_100pct'] > 0).sum() if len(ls) > 0 else 0,
            'Lines stressed (>80%)': (ls['hours_above_80pct'] > 0).sum() if len(ls) > 0 else 0,
            'Max line loading (%)': ls['max_loading_pct'].max() if len(ls) > 0 else 0,
        }
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "tables" / "scenario_comparison.csv", index=False)

    # Print
    print("\n" + summary.to_string(index=False))
    print("\n  Saved: scenario_comparison.csv")

    return summary

# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main():
    global SCENARIOS_DIR, RESULTS_DIR

    print("=" * 60)
    print("TELEMARK POWER GRID - ANALYSIS")
    print("=" * 60)

    grid = prompt_grid_choice()
    if grid == 'future':
        SCENARIOS_DIR = BASE_DIR / "scenarios" / "future"
        RESULTS_DIR = BASE_DIR / "results" / "futureGrid"
        print(f"  -> Using FUTURE grid")
    else:
        SCENARIOS_DIR = BASE_DIR / "scenarios"
        RESULTS_DIR = BASE_DIR / "results"
        print(f"  -> Using CURRENT grid")
    print(f"     scenarios: {SCENARIOS_DIR}")
    print(f"     results:   {RESULTS_DIR}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR / "plots", exist_ok=True)
    os.makedirs(RESULTS_DIR / "tables", exist_ok=True)

    # Load all scenarios
    scenarios = load_all_scenarios()

    # Run OPF for each scenario
    print("\n" + "=" * 60)
    print("RUNNING OPTIMAL POWER FLOW")
    print("=" * 60)

    dispatch_results = {}
    loading_results = {}
    ie_results = {}

    for key, n in scenarios.items():
        success = run_lopf(n, key)

        if success:
            # Export solved hourly dispatch and line flows immediately after OPF
            n.generators_t.p.to_csv(os.path.join(RESULTS_DIR, f"generators-p_{key}.csv"))
            n.lines_t.p0.to_csv(os.path.join(RESULTS_DIR, f"lines-p0_{key}.csv"))
            
            print(f"    Saved: generators-p_{key}.csv")
            print(f"    Saved: lines-p0_{key}.csv")
            print(f"    generators_t.p shape: {n.generators_t.p.shape}")
            print(f"    lines_t.p0 shape: {n.lines_t.p0.shape}")
            
            dispatch_results[key] = analyze_dispatch(n, key)
            loading_results[key] = analyze_line_loading(n, key)
            ie_results[key] = analyze_import_export(n, key)
            identify_bottlenecks(loading_results[key][0], key)

            # Export per-line statistics for result tables
            line_stats = loading_results[key][0]
            line_stats.to_csv(RESULTS_DIR / "tables" / f"line_stats_{key}.csv")
            print(f"    Saved: tables/line_stats_{key}.csv")
    
    
    # Summary table
    summary = create_summary_table(dispatch_results, loading_results,
                                    ie_results, scenarios)

    
    # MAIN PLOTTING + EXPORT SECTION

    print("\n" + "=" * 60)
    print("EXPORTING HOURLY RESULTS")
    print("=" * 60)

    # Extract hourly results for each scenario
    hourly_results = {}
    for scenario_name, network in scenarios.items():
        hourly_results[scenario_name] = extract_hourly_results(network, scenario_name)

    # Export to CSV
    os.makedirs(os.path.join(RESULTS_DIR, 'plots'), exist_ok=True)
    export_hourly_results(hourly_results, RESULTS_DIR)
    export_line_flows(scenarios, RESULTS_DIR) 


    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\n  Results saved to: {RESULTS_DIR}")

    return scenarios, dispatch_results, loading_results, ie_results, hourly_results, summary


if __name__ == "__main__":
    scenarios, dispatch, loading, ie, hourly_results, summary = main()