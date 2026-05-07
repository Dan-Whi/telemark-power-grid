# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Scenario Definitions
===========================================
Master Thesis Project

Load the base case network (with loads) and create
scenario variants for analysis.

Scenarios:
  1. Base case      — Current 2024 demand, existing generation
  2. Increased demand — Scaled industry + Google datacenter
  3. Co-located SMRs — Increased demand + 3x 300MW SMRs (staggered outages)
  4. Large nuclear   — Increased demand + 1x 1000MW plant

Input:  telemark_loaded_network/ (from TelemarkLoadAssignment.py)
Output: Scenario network objects (passed to analysis script)

Author: Daniel James Whiting
Date: 2026
"""

import pypsa
import pandas as pd
import numpy as np
import os
import copy
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
LOADED_NETWORK_DIR = BASE_DIR / "telemark_loaded_network"
SCENARIOS_SUBDIR = BASE_DIR / "scenarios"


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

# - Demand scaling
# Increase = (future - current) / current
# Multiplier = 1 + increase
PORSGRUNN_INDUSTRY_MULTIPLIER = 4.12   # 312% increase
BAMBLE_INDUSTRY_MULTIPLIER = 2.16      # 116% increase

# - Google datacenter
DATACENTER_BUS = 'Gromstul_132'
DATACENTER_FULL_CAPACITY_MW = 840.0
DATACENTER_CAPACITY_FACTOR = 0.80      # 80% of full capacity
DATACENTER_MW = DATACENTER_FULL_CAPACITY_MW * DATACENTER_CAPACITY_FACTOR  # 672 MW

# - SMR (Small Modular Reactor)
SMR_CAPACITY_MW = 300.0
SMR_HEROYA_BUS     = 'Herøya_3_132'                  # Co-located with Porsgrunn industry (central node, 95 % feed)
SMR_DATACENTER_BUS = 'Gromstul_132'                  # Co-located with Google datacenter
SMR_BAMBLE_BUS     = 'RØNNINGEN_TRANSFORMATORSTASJON' # Co-located with Bamble industry

# - Large conventional nuclear
LARGE_NUCLEAR_MW = 1000.0
LARGE_NUCLEAR_BUS = 'Rød_420'          # Connected to 420 kV transmission hub

# - Nuclear availability / planned outage
# Plants run at 100% except for an annual refueling/maintenance outage.
# Scenario 4 (large nuclear): single 35-day outage in early summer (~90% CF).
# Scenario 3 (SMRs): three staggered 25-day outages so only one of the three
# units is offline at a time. Each unit's window is the lowest 25-day rolling
# load window for its relevant region in 2024 (subject to non-overlap):
#   - Datacenter : Jun 01 – Jun 25  (lowest non-overlapping Telemark/Grenland
#                                    total-load window — datacenter load is flat,
#                                    so system-wide demand is the relevant metric)
#   - Herøya     : Jun 27 – Jul 22  (Porsgrunn industry annual minimum)
#   - Bamble     : Aug 28 – Sep 22  (Bamble industry annual minimum)
NUCLEAR_OUTAGE_START = "2024-06-01"    # Default (large nuclear) start
NUCLEAR_OUTAGE_END   = "2024-07-05"    # Default (large nuclear) end (~35 days → ~90% CF)

SMR_OUTAGE_DATACENTER = ("2024-06-01", "2024-06-25")
SMR_OUTAGE_HEROYA     = ("2024-06-27", "2024-07-22")
SMR_OUTAGE_BAMBLE     = ("2024-08-28", "2024-09-22")


# --------------------------------------------------------------------------
# NUCLEAR AVAILABILITY HELPER
# --------------------------------------------------------------------------

def nuclear_availability(snapshots, start=NUCLEAR_OUTAGE_START,
                         end=NUCLEAR_OUTAGE_END, label="Nuclear"):
    """
    Return a p_max_pu Series (indexed by snapshots) for a nuclear generator.
    Plant runs at 1.0 except during the planned maintenance outage
    (start to end, inclusive), where it is set to 0.0.
    """
    profile = pd.Series(1.0, index=snapshots)
    outage = (snapshots >= start) & (snapshots <= end)
    profile[outage] = 0.0
    outage_days = outage.sum() / 24
    cf = profile.mean() * 100
    print(f"  {label} availability: {cf:.1f}% CF "
          f"({outage_days:.0f}-day outage {start} to {end})")
    return profile


# --------------------------------------------------------------------------
# LOAD BASE NETWORK
# --------------------------------------------------------------------------

def load_base_network():
    """Load the base case network with loads."""
    print("Loading base case network...")
    network = pypsa.Network()
    network.import_from_csv_folder(str(LOADED_NETWORK_DIR))
    print(f"  Buses: {len(network.buses)}, Lines: {len(network.lines)}, "
          f"Generators: {len(network.generators)}, Loads: {len(network.loads)}")
    print(f"  Snapshots: {len(network.snapshots)}")
    return network


# --------------------------------------------------------------------------
# SCENARIO 1: BASE CASE
# --------------------------------------------------------------------------

def create_base_scenario(network):
    """
    Base case — no changes, just return the network as-is.
    Current 2024 demand with existing hydro + solar generation.
    """
    print("\n" + "=" * 60)
    print("SCENARIO 1: BASE CASE")
    print("=" * 60)

    n = network.copy()

    total_load = n.loads_t.p_set.sum(axis=1)
    total_gen = n.generators['p_nom'].sum()

    print(f"  Total generation capacity: {total_gen:.0f} MW")
    print(f"  Peak demand: {total_load.max():.1f} MW")
    print(f"  Annual demand: {total_load.sum() / 1000:.1f} GWh")
    print(f"  No modifications")

    return n


# --------------------------------------------------------------------------
# SCENARIO 2: INCREASED DEMAND
# --------------------------------------------------------------------------

def create_increased_demand_scenario(network):
    """
    Increased demand scenario:
      - Porsgrunn industry scaled by 4.12x
      - Bamble industry scaled by 2.16x
      - Google datacenter at Rød (672 MW constant)
    """
    print("\n" + "=" * 60)
    print("SCENARIO 2: INCREASED DEMAND")
    print("=" * 60)

    n = network.copy()
    p_set = n.loads_t.p_set.copy()

    # --- Scale Porsgrunn industry ---
    porsgrunn_industry_loads = [
        col for col in p_set.columns
        if '_Porsgrunn_' in col and '_industry_' in col
    ]
    if porsgrunn_industry_loads:
        old_peak = p_set[porsgrunn_industry_loads].sum(axis=1).max()
        p_set[porsgrunn_industry_loads] *= PORSGRUNN_INDUSTRY_MULTIPLIER
        new_peak = p_set[porsgrunn_industry_loads].sum(axis=1).max()
        print(f"  Porsgrunn industry: {old_peak:.1f} -> {new_peak:.1f} MW peak "
              f"(x{PORSGRUNN_INDUSTRY_MULTIPLIER})")
    else:
        print("  WARNING: No Porsgrunn industry loads found!")

    # --- Scale Bamble industry ---
    bamble_industry_loads = [
        col for col in p_set.columns
        if '_Bamble_' in col and '_industry_' in col
    ]
    if bamble_industry_loads:
        old_peak = p_set[bamble_industry_loads].sum(axis=1).max()
        p_set[bamble_industry_loads] *= BAMBLE_INDUSTRY_MULTIPLIER
        new_peak = p_set[bamble_industry_loads].sum(axis=1).max()
        print(f"  Bamble industry: {old_peak:.1f} -> {new_peak:.1f} MW peak "
              f"(x{BAMBLE_INDUSTRY_MULTIPLIER})")
    else:
        print("  WARNING: No Bamble industry loads found!")

    # --- Add Google datacenter ---
    dc_name = "LOAD_Datacenter_Google"
    dc_profile = np.full(len(n.snapshots), DATACENTER_MW)

    n.add("Load", dc_name, bus=DATACENTER_BUS, p_set=DATACENTER_MW)
    p_set[dc_name] = dc_profile
    print(f"  Datacenter at {DATACENTER_BUS}: {DATACENTER_MW:.0f} MW constant "
          f"(80% of {DATACENTER_FULL_CAPACITY_MW:.0f} MW)")

    # Apply updated load profiles
    n.loads_t.p_set = p_set

    # Summary
    total_load = p_set.sum(axis=1)
    print(f"\n  Total peak demand: {total_load.max():.1f} MW")
    print(f"  Total annual demand: {total_load.sum() / 1000:.1f} GWh")

    return n


# --------------------------------------------------------------------------
# SCENARIO 3: CO-LOCATED SMRs
# --------------------------------------------------------------------------

def create_smr_scenario(network):
    """
    Co-located SMRs scenario:
      - Same increased demand as Scenario 2
      - 300 MW SMR at Herøya     (co-located with Porsgrunn industry)
      - 300 MW SMR at Gromstul   (co-located with Google datacenter)
      - 300 MW SMR at Rønningen  (co-located with Bamble industry)
      - Outages staggered so only one unit is offline at a time, each
        aligned with its host area's lowest 25-day load window in 2024.
    """
    print("\n" + "=" * 60)
    print("SCENARIO 3: CO-LOCATED SMRs")
    print("=" * 60)

    # Start from the increased demand scenario
    n = create_increased_demand_scenario(network)
    print()  # spacing after demand output

    smr_units = [
        ("NUCLEAR_SMR_Herøya",     SMR_HEROYA_BUS,     SMR_OUTAGE_HEROYA,     "SMR Herøya"),
        ("NUCLEAR_SMR_Datacenter", SMR_DATACENTER_BUS, SMR_OUTAGE_DATACENTER, "SMR Datacenter"),
        ("NUCLEAR_SMR_Bamble",     SMR_BAMBLE_BUS,     SMR_OUTAGE_BAMBLE,     "SMR Bamble"),
    ]
    for name, bus, (start, end), label in smr_units:
        n.add("Generator",
              name,
              bus=bus,
              p_nom=SMR_CAPACITY_MW,
              carrier="nuclear",
              marginal_cost=9.00)
        n.generators_t.p_max_pu[name] = nuclear_availability(
            n.snapshots, start=start, end=end, label=label)
        print(f"  SMR at {bus}: {SMR_CAPACITY_MW:.0f} MW")

    total_nuclear = SMR_CAPACITY_MW * len(smr_units)
    print(f"\n  Total nuclear capacity: {total_nuclear:.0f} MW")
    print(f"  Total generation capacity: {n.generators['p_nom'].sum():.0f} MW")

    return n


# --------------------------------------------------------------------------
# SCENARIO 4: LARGE NUCLEAR PLANT
# --------------------------------------------------------------------------

def create_large_nuclear_scenario(network):
    """
    Large nuclear scenario:
      - Same increased demand as Scenario 2
      - 1000 MW conventional nuclear at Grenland_420
    """
    print("\n" + "=" * 60)
    print("SCENARIO 4: LARGE NUCLEAR PLANT")
    print("=" * 60)

    # Start from the increased demand scenario
    n = create_increased_demand_scenario(network)
    print()  # spacing after demand output

    # --- Large nuclear plant ---
    n.add("Generator",
          "NUCLEAR_Large_Grenland",
          bus=LARGE_NUCLEAR_BUS,
          p_nom=LARGE_NUCLEAR_MW,
          carrier="nuclear",
          marginal_cost=9.00)
    n.generators_t.p_max_pu["NUCLEAR_Large_Grenland"] = nuclear_availability(n.snapshots)
    print(f"  Nuclear plant at {LARGE_NUCLEAR_BUS}: {LARGE_NUCLEAR_MW:.0f} MW")
    print(f"  Total generation capacity: {n.generators['p_nom'].sum():.0f} MW")

    return n


# --------------------------------------------------------------------------
# SUMMARY COMPARISON
# --------------------------------------------------------------------------

def compare_scenarios(scenarios):
    """Print a comparison table of all scenarios."""
    print("\n" + "=" * 60)
    print("SCENARIO COMPARISON")
    print("=" * 60)

    print(f"\n  {'Scenario':<25s} {'Peak MW':>10s} {'Annual GWh':>12s} "
          f"{'Gen Cap MW':>12s} {'Nuclear MW':>12s}")
    print("  " + "-" * 71)

    for name, n in scenarios.items():
        total_load = n.loads_t.p_set.sum(axis=1)
        peak = total_load.max()
        annual = total_load.sum() / 1000
        gen_cap = n.generators['p_nom'].sum()
        nuclear = n.generators[
            n.generators['carrier'] == 'nuclear']['p_nom'].sum()

        print(f"  {name:<25s} {peak:10.1f} {annual:12.1f} "
              f"{gen_cap:12.0f} {nuclear:12.0f}")

    print()


# --------------------------------------------------------------------------
# EXPORT SCENARIOS
# --------------------------------------------------------------------------

def export_scenario(network, name):
    """Export a scenario network to its own folder."""
    output_dir = SCENARIOS_SUBDIR / name
    os.makedirs(output_dir, exist_ok=True)
    network.export_to_csv_folder(str(output_dir))
    print(f"  Exported '{name}' to {output_dir}/")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main():
    global LOADED_NETWORK_DIR, SCENARIOS_SUBDIR

    print("=" * 60)
    print("TELEMARK POWER GRID - SCENARIO DEFINITIONS")
    print("=" * 60)

    grid = prompt_grid_choice()
    if grid == 'future':
        LOADED_NETWORK_DIR = BASE_DIR / "telemark_loaded_network_future"
        SCENARIOS_SUBDIR = BASE_DIR / "scenarios" / "future"
        print(f"  -> Using FUTURE grid  ({LOADED_NETWORK_DIR.name})")
    else:
        LOADED_NETWORK_DIR = BASE_DIR / "telemark_loaded_network"
        SCENARIOS_SUBDIR = BASE_DIR / "scenarios"
        print(f"  -> Using CURRENT grid  ({LOADED_NETWORK_DIR.name})")

    # Load base network
    base_network = load_base_network()

    # Create all scenarios
    scenarios = {}

    scenarios['1_base'] = create_base_scenario(base_network)
    scenarios['2_increased_demand'] = create_increased_demand_scenario(base_network)
    scenarios['3_colocated_smr'] = create_smr_scenario(base_network)
    scenarios['4_large_nuclear'] = create_large_nuclear_scenario(base_network)

    # Compare
    compare_scenarios(scenarios)

    # Export
    print("--- Exporting scenarios ---")
    for name, n in scenarios.items():
        export_scenario(n, name)

    print("\n" + "=" * 60)
    print("ALL SCENARIOS CREATED")
    print("=" * 60)

    return scenarios


if __name__ == "__main__":
    scenarios = main()

