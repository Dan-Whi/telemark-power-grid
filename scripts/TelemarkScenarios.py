"""
Load the base case network (with loads) and build four scenario variants:

  1. Base case        - 2024 demand, existing generation
  2. Increased demand - scaled industry + Google datacenter
  3. Co-located SMRs  - increased demand + 3x 300 MW SMRs (staggered outages)
  4. Large nuclear    - increased demand + 1x 1000 MW plant

Input:  telemark_loaded_network/ (from TelemarkLoadAssignment.py)
Output: per-scenario network folders under scenarios/
"""

import pypsa
import pandas as pd
import numpy as np
import os
import copy
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
LOADED_NETWORK_DIR = BASE_DIR / "telemark_loaded_network"
SCENARIOS_SUBDIR = BASE_DIR / "scenarios"


def prompt_grid_choice():
    while True:
        ans = input("\nSelect grid  [c]urrent / [f]uture (default c): "
                    ).strip().lower()
        if ans in ('', 'c', 'current'):
            return 'current'
        if ans in ('f', 'future'):
            return 'future'
        print("  Please enter 'c' or 'f'.")

# Demand scaling. Increase = (future - current) / current; multiplier = 1 + increase.
PORSGRUNN_INDUSTRY_MULTIPLIER = 4.12   # 312% increase
BAMBLE_INDUSTRY_MULTIPLIER = 2.16      # 116% increase

# Google datacenter
DATACENTER_BUS = 'Gromstul_132'
DATACENTER_FULL_CAPACITY_MW = 840.0
DATACENTER_CAPACITY_FACTOR = 0.80
DATACENTER_MW = DATACENTER_FULL_CAPACITY_MW * DATACENTER_CAPACITY_FACTOR  # 672 MW

# SMRs (Small Modular Reactors)
SMR_CAPACITY_MW = 300.0
SMR_HEROYA_BUS     = 'Herøya_3_132'                  # Porsgrunn industry (central node, 95% feed)
SMR_DATACENTER_BUS = 'Gromstul_132'                  # Google datacenter
SMR_BAMBLE_BUS     = 'RØNNINGEN_TRANSFORMATORSTASJON' # Bamble industry

# Large conventional nuclear
LARGE_NUCLEAR_MW = 1000.0
LARGE_NUCLEAR_BUS = 'Rød_420'

# Nuclear availability / planned outage.
# Plants run at 100% except for an annual refueling/maintenance outage.
# Scenario 4 (large nuclear): single 35-day outage in early summer (~90% CF).
# Scenario 3 (SMRs): three staggered 25-day outages so only one of the three
# units is offline at a time. Each unit's window is the lowest 25-day rolling
# load window for its region in 2024 (subject to non-overlap):
#   - Datacenter : Jun 01 - Jun 25  (datacenter load is flat, so system-wide
#                                    demand is the relevant metric)
#   - Herøya     : Jun 27 - Jul 22  (Porsgrunn industry annual minimum)
#   - Bamble     : Aug 28 - Sep 22  (Bamble industry annual minimum)
NUCLEAR_OUTAGE_START = "2024-06-01"
NUCLEAR_OUTAGE_END   = "2024-07-05"    # 35-day outage -> ~90% CF

SMR_OUTAGE_DATACENTER = ("2024-06-01", "2024-06-25")
SMR_OUTAGE_HEROYA     = ("2024-06-27", "2024-07-22")
SMR_OUTAGE_BAMBLE     = ("2024-08-28", "2024-09-22")


def nuclear_availability(snapshots, start=NUCLEAR_OUTAGE_START,
                         end=NUCLEAR_OUTAGE_END, label="Nuclear"):
    """p_max_pu series indexed by snapshots: 1.0 outside the planned outage, 0.0 inside."""
    profile = pd.Series(1.0, index=snapshots)
    outage = (snapshots >= start) & (snapshots <= end)
    profile[outage] = 0.0
    outage_days = outage.sum() / 24
    cf = profile.mean() * 100
    print(f"  {label} availability: {cf:.1f}% CF "
          f"({outage_days:.0f}-day outage {start} to {end})")
    return profile


def load_base_network():
    print("Loading base case network...")
    network = pypsa.Network()
    network.import_from_csv_folder(str(LOADED_NETWORK_DIR))
    print(f"  Buses: {len(network.buses)}, Lines: {len(network.lines)}, "
          f"Generators: {len(network.generators)}, Loads: {len(network.loads)}")
    print(f"  Snapshots: {len(network.snapshots)}")
    return network


def create_base_scenario(network):
    print("\nScenario 1: base case")

    n = network.copy()

    total_load = n.loads_t.p_set.sum(axis=1)
    total_gen = n.generators['p_nom'].sum()

    print(f"  Total generation capacity: {total_gen:.0f} MW")
    print(f"  Peak demand: {total_load.max():.1f} MW")
    print(f"  Annual demand: {total_load.sum() / 1000:.1f} GWh")

    return n


def create_increased_demand_scenario(network):
    """Porsgrunn industry x4.12, Bamble industry x2.16, plus a 672 MW constant
    Google datacenter at Gromstul."""
    print("\nScenario 2: increased demand")

    n = network.copy()
    p_set = n.loads_t.p_set.copy()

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
        print("  WARNING: no Porsgrunn industry loads found")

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
        print("  WARNING: no Bamble industry loads found")

    dc_name = "LOAD_Datacenter_Google"
    dc_profile = np.full(len(n.snapshots), DATACENTER_MW)

    n.add("Load", dc_name, bus=DATACENTER_BUS, p_set=DATACENTER_MW)
    p_set[dc_name] = dc_profile
    print(f"  Datacenter at {DATACENTER_BUS}: {DATACENTER_MW:.0f} MW constant "
          f"(80% of {DATACENTER_FULL_CAPACITY_MW:.0f} MW)")

    n.loads_t.p_set = p_set

    total_load = p_set.sum(axis=1)
    print(f"\n  Total peak demand: {total_load.max():.1f} MW")
    print(f"  Total annual demand: {total_load.sum() / 1000:.1f} GWh")

    return n


def create_smr_scenario(network):
    """Increased demand plus three 300 MW SMRs (Herøya, Gromstul, Rønningen)
    with staggered 25-day outages so only one is offline at a time."""
    print("\nScenario 3: co-located SMRs")

    n = create_increased_demand_scenario(network)
    print()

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


def create_large_nuclear_scenario(network):
    """Increased demand plus one 1000 MW conventional nuclear plant at Rød_420."""
    print("\nScenario 4: large nuclear plant")

    n = create_increased_demand_scenario(network)
    print()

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


def compare_scenarios(scenarios):
    print("\nScenario comparison")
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


def export_scenario(network, name):
    output_dir = SCENARIOS_SUBDIR / name
    os.makedirs(output_dir, exist_ok=True)
    network.export_to_csv_folder(str(output_dir))
    print(f"  Exported '{name}' to {output_dir}/")


def main():
    global LOADED_NETWORK_DIR, SCENARIOS_SUBDIR

    print("Telemark scenario definitions")

    grid = prompt_grid_choice()
    if grid == 'future':
        LOADED_NETWORK_DIR = BASE_DIR / "telemark_loaded_network_future"
        SCENARIOS_SUBDIR = BASE_DIR / "scenarios" / "future"
        print(f"  Using FUTURE grid  ({LOADED_NETWORK_DIR.name})")
    else:
        LOADED_NETWORK_DIR = BASE_DIR / "telemark_loaded_network"
        SCENARIOS_SUBDIR = BASE_DIR / "scenarios"
        print(f"  Using CURRENT grid  ({LOADED_NETWORK_DIR.name})")

    base_network = load_base_network()

    scenarios = {}
    scenarios['1_base'] = create_base_scenario(base_network)
    scenarios['2_increased_demand'] = create_increased_demand_scenario(base_network)
    scenarios['3_colocated_smr'] = create_smr_scenario(base_network)
    scenarios['4_large_nuclear'] = create_large_nuclear_scenario(base_network)

    compare_scenarios(scenarios)

    print("Exporting scenarios")
    for name, n in scenarios.items():
        export_scenario(n, name)

    print("\nAll scenarios created")

    return scenarios


if __name__ == "__main__":
    scenarios = main()
