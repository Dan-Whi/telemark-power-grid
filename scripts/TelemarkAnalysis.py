# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Analysis
===============================
Master Thesis Project

PHASE 4: Run linear OPF on all scenarios and produce comparative analysis.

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

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
SCENARIOS_DIR = BASE_DIR / "scenarios"
RESULTS_DIR = BASE_DIR / "results"

SCENARIO_NAMES = {
    '1_base': 'Base case',
    '2_increased_demand': 'Increased demand',
    '3_colocated_smr': 'Co-located SMRs',
    '4_large_nuclear': 'Large nuclear',
}

# Create results directory
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR / "plots", exist_ok=True)
os.makedirs(RESULTS_DIR / "tables", exist_ok=True)


# ============================================================================
# LOAD SCENARIOS
# ============================================================================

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


# ============================================================================
# RUN LINEAR OPF
# ============================================================================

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


# ============================================================================
# ANALYSIS 1: DISPATCH SUMMARY
# ============================================================================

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


# ============================================================================
# ANALYSIS 2: LINE LOADING
# ============================================================================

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


# ============================================================================
# ANALYSIS 3: IMPORT/EXPORT BALANCE
# ============================================================================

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


# ============================================================================
# ANALYSIS 4: BOTTLENECK IDENTIFICATION
# ============================================================================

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


# ============================================================================
# PLOTTING
# ============================================================================

def plot_dispatch_comparison(dispatch_results):
    """Plot dispatch stacked area for each scenario."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)

    carrier_colors = {
        'hydro': '#1976D2',
        'solar': '#FFC107',
        'nuclear': '#E91E63',
        'external_grid': '#78909C',
    }

    for ax, (scenario, dispatch) in zip(axes.flat, dispatch_results.items()):
        label = SCENARIO_NAMES.get(scenario, scenario)

        # Order: hydro, nuclear, solar, external
        order = ['hydro', 'nuclear', 'solar', 'external_grid']
        available = [c for c in order if c in dispatch.columns]

        ax.stackplot(dispatch.index, *[dispatch[c].values for c in available],
                     labels=available,
                     colors=[carrier_colors.get(c, '#999') for c in available],
                     alpha=0.8)
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.set_ylabel('MW')
        ax.legend(loc='upper right', fontsize=7)
        ax.set_ylim(bottom=0)

    axes[1, 0].set_xlabel('Time')
    axes[1, 1].set_xlabel('Time')
    for ax in axes.flat:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))

    fig.suptitle('Generator dispatch by scenario', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plots" / "dispatch_comparison.png",
                dpi=200, bbox_inches='tight')
    print("  Saved: dispatch_comparison.png")
    plt.show()


def plot_line_loading_comparison(loading_results):
    """Plot top loaded lines across scenarios."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    for ax, (scenario, (line_stats, _)) in zip(axes.flat, loading_results.items()):
        label = SCENARIO_NAMES.get(scenario, scenario)
        top = line_stats.nlargest(15, 'max_loading_pct')

        colors = ['#D32F2F' if x > 100 else '#FF9800' if x > 80 else '#4CAF50'
                  for x in top['max_loading_pct']]
        ax.barh(range(len(top)), top['max_loading_pct'], color=colors)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([n[:30] for n in top.index], fontsize=7)
        ax.axvline(100, color='red', linewidth=0.8, linestyle='--', alpha=0.7)
        ax.axvline(80, color='orange', linewidth=0.8, linestyle='--', alpha=0.7)
        ax.set_xlabel('Max loading (%)')
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.invert_yaxis()

    fig.suptitle('Top 15 most loaded lines by scenario', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plots" / "line_loading_comparison.png",
                dpi=200, bbox_inches='tight')
    print("  Saved: line_loading_comparison.png")
    plt.show()


def plot_import_export_comparison(ie_results):
    """Plot import/export balance across scenarios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    scenarios = list(ie_results.keys())
    labels = [SCENARIO_NAMES.get(s, s) for s in scenarios]

    # Bar chart: annual import/export
    imports = [ie_results[s]['import_gwh'] for s in scenarios]
    exports = [-ie_results[s]['export_gwh'] for s in scenarios]
    x = range(len(scenarios))

    ax1.bar(x, imports, color='#1976D2', alpha=0.8, label='Import')
    ax1.bar(x, exports, color='#E91E63', alpha=0.8, label='Export')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
    ax1.set_ylabel('GWh')
    ax1.set_title('Annual import/export', fontsize=11, fontweight='bold')
    ax1.legend()
    ax1.axhline(0, color='black', linewidth=0.5)

    # Import share
    shares = [ie_results[s]['import_share_pct'] for s in scenarios]
    colors = ['#4CAF50' if s < 30 else '#FF9800' if s < 50 else '#D32F2F'
              for s in shares]
    ax2.bar(x, shares, color=colors, alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
    ax2.set_ylabel('Import share (%)')
    ax2.set_title('Grid import as % of demand', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plots" / "import_export_comparison.png",
                dpi=200, bbox_inches='tight')
    print("  Saved: import_export_comparison.png")
    plt.show()


def plot_import_timeseries(ie_results):
    """Plot hourly import/export for all scenarios."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), sharex=True, sharey=True)

    for ax, (scenario, data) in zip(axes.flat, ie_results.items()):
        label = SCENARIO_NAMES.get(scenario, scenario)
        ts = data['timeseries']

        # Resample to daily average for readability
        daily = ts.resample('D').mean()
        pos = daily.clip(lower=0)
        neg = daily.clip(upper=0)

        ax.fill_between(daily.index, pos, color='#1976D2', alpha=0.6, label='Import')
        ax.fill_between(daily.index, neg, color='#E91E63', alpha=0.6, label='Export')
        ax.axhline(0, color='black', linewidth=0.5)
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.set_ylabel('MW (daily avg)')
        ax.legend(fontsize=7)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))

    fig.suptitle('External grid flow (daily average)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plots" / "import_timeseries.png",
                dpi=200, bbox_inches='tight')
    print("  Saved: import_timeseries.png")
    plt.show()


# ============================================================================
# SUMMARY TABLE
# ============================================================================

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


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("TELEMARK POWER GRID - ANALYSIS")
    print("=" * 60)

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
            dispatch_results[key] = analyze_dispatch(n, key)
            loading_results[key] = analyze_line_loading(n, key)
            ie_results[key] = analyze_import_export(n, key)
            identify_bottlenecks(loading_results[key][0], key)

    # Summary table
    summary = create_summary_table(dispatch_results, loading_results,
                                    ie_results, scenarios)

    # Plots
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)

    if dispatch_results:
        plot_dispatch_comparison(dispatch_results)
    if loading_results:
        plot_line_loading_comparison(loading_results)
    if ie_results:
        plot_import_export_comparison(ie_results)
        plot_import_timeseries(ie_results)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\n  Results saved to: {RESULTS_DIR}")

    return scenarios, dispatch_results, loading_results, ie_results, summary


if __name__ == "__main__":
    scenarios, dispatch, loading, ie, summary = main()