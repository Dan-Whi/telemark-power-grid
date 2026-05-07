# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Statnett Future Grid Upgrades
=====================================================
Master Thesis Project

Loads the base loaded network and applies Statnett's planned
future 420 kV grid upgrades one at a time. Exports the modified
network to `telemark_loaded_network_future/` so it can be run
through the scenario + analysis pipeline separately from the
current grid.

Upgrades applied:
  1. New 420 kV corridor Holen - Tokke - Reskjem and
     Eiker (Flesaker) - Reskjem - Rød

Input:  telemark_loaded_network/ (from TelemarkLoadAssignment.py)
Output: telemark_loaded_network_future/

Author: Daniel James Whiting
Date: 2026
"""

import math
import sys
import pypsa
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from TelemarkLoadAssignment import export_interactive_maps

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
LOADED_NETWORK_DIR = BASE_DIR / "telemark_loaded_network"
FUTURE_NETWORK_DIR = BASE_DIR / "telemark_loaded_network_future"

# - 420 kV line parameters (matches TelemarkNetworkTopology.LINE_PARAMS)
LINE_420_R_PER_KM = 0.028
LINE_420_X_PER_KM = 0.270
LINE_420_S_NOM = 1500.0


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


def add_420_line(network, name, bus0, bus1):
    """Add a 420 kV line using standard impedance params and euclidean length."""
    x0, y0 = network.buses.loc[bus0, 'x'], network.buses.loc[bus0, 'y']
    x1, y1 = network.buses.loc[bus1, 'x'], network.buses.loc[bus1, 'y']
    length_km = math.hypot(x1 - x0, y1 - y0) / 1000.0
    network.add(
        "Line", name,
        bus0=bus0, bus1=bus1,
        r=LINE_420_R_PER_KM * length_km,
        x=LINE_420_X_PER_KM * length_km,
        s_nom=LINE_420_S_NOM,
        length=length_km,
        v_nom=420.0,
    )
    print(f"  Added 420 kV line: {name}  ({length_km:.1f} km)")


def upgrade_line_to_420(network, line_name, new_bus0=None, new_bus1=None):
    """
    Upgrade an existing 300 kV line to 420 kV in place. Recomputes r/x from
    existing length and applies standard 420 kV parameters. Optionally
    reassigns endpoints (for moving a line from Tokke 300 -> Tokke_420 etc).
    """
    if line_name not in network.lines.index:
        print(f"  WARNING: line '{line_name}' not found — skip")
        return
    ln = network.lines.loc[line_name]
    length_km = float(ln['length'])
    if new_bus0 is not None:
        network.lines.at[line_name, 'bus0'] = new_bus0
    if new_bus1 is not None:
        network.lines.at[line_name, 'bus1'] = new_bus1
    network.lines.at[line_name, 'r'] = LINE_420_R_PER_KM * length_km
    network.lines.at[line_name, 'x'] = LINE_420_X_PER_KM * length_km
    network.lines.at[line_name, 's_nom'] = LINE_420_S_NOM
    network.lines.at[line_name, 'v_nom'] = 420.0
    b0 = network.lines.at[line_name, 'bus0']
    b1 = network.lines.at[line_name, 'bus1']
    print(f"  Upgraded to 420 kV: '{line_name}'  {b0} -> {b1}  ({length_km:.1f} km)")


def remove_line(network, line_name):
    if line_name in network.lines.index:
        network.remove("Line", line_name)
        print(f"  Removed line: '{line_name}'")
    else:
        print(f"  WARNING: line '{line_name}' not found — skip remove")


def remove_bus(network, bus_name):
    """Remove a bus AND every component attached to it (PyPSA doesn't cascade)."""
    if bus_name not in network.buses.index:
        print(f"  WARNING: bus '{bus_name}' not found — skip remove")
        return

    # Generators / loads / stores attached to this bus
    for comp in ('Generator', 'Load', 'StorageUnit', 'Store'):
        df = getattr(network, comp.lower() + 's', None)
        if df is None or df.empty:
            continue
        attached = df.index[df['bus'] == bus_name].tolist()
        for name in attached:
            network.remove(comp, name)
            print(f"  Removed {comp.lower()}: {name}")

    # Lines with either end on this bus
    line_hits = network.lines.index[
        (network.lines['bus0'] == bus_name) |
        (network.lines['bus1'] == bus_name)
    ].tolist()
    for name in line_hits:
        network.remove("Line", name)
        print(f"  Removed dangling line: {name}")

    # Links with either end on this bus
    link_hits = network.links.index[
        (network.links['bus0'] == bus_name) |
        (network.links['bus1'] == bus_name)
    ].tolist()
    for name in link_hits:
        network.remove("Link", name)
        print(f"  Removed dangling link: {name}")

    network.remove("Bus", bus_name)
    print(f"  Removed bus: {bus_name}")


def flip_bus_voltage(network, bus_name, new_v_nom=420.0):
    if bus_name in network.buses.index:
        old = network.buses.at[bus_name, 'v_nom']
        network.buses.at[bus_name, 'v_nom'] = new_v_nom
        print(f"  Flipped bus {bus_name}: {old:.0f} -> {new_v_nom:.0f} kV")
    else:
        print(f"  WARNING: bus '{bus_name}' not found — skip flip")


# --------------------------------------------------------------------------
# UPGRADE 1: Holen - Tokke - Reskjem  +  Eiker - Reskjem - Rød
# --------------------------------------------------------------------------

def upgrade_statnett_future_grid(network):
    """
    Statnett future grid restructuring:

    - Add 420 kV switching stations: Tokke_420 (co-located with Tokke 300),
      Reskjem_420 (new, 59.54606 N / 9.09701 E), Songa_420 (co-located with
      Songa 300), and external point EXT_Eiker_420 (co-located with the
      removed EXT_Flesaker).
    - Flip v_nom 300 -> 420 on buses that only carry upgraded lines:
      EXT_Kvanndal, Kjela, Flatin, Vemorktoppen_300.
    - Upgrade all 300 kV lines to 420 kV except (these stay at 300 kV):
      Vinje - Songa, Eidsborg - Vinje, Tokke - T_Eidsborg, Lio - Eidsborg.
    - Reroute Tokke - Førre line to EXT_Holen (drop EXT_Førre).
    - Reroute Tokke - Flesaker via Reskjem
      (Tokke_420 - Reskjem_420 - EXT_Eiker_420).
    - Reroute T_Flatin - Rød via Reskjem
      (Flatin - Reskjem_420 - Rød_420).
    - Remove EXT_Førre and EXT_Flesaker (superseded).

    Transformer links at Tokke / Songa between 300 and 420 kV buses are
    deliberately omitted for now (pending confirmation).
    """
    print("\n" + "=" * 60)
    print("UPGRADE: Statnett future 420 kV grid")
    print("=" * 60)

    # --- 1. New 420 kV buses ---
    print("\n-- New 420 kV buses --")
    tokke_xy = (network.buses.loc['Tokke', 'x'], network.buses.loc['Tokke', 'y'])
    network.add("Bus", "Tokke_420", v_nom=420.0, x=tokke_xy[0], y=tokke_xy[1])
    print(f"  Added Tokke_420 @ ({tokke_xy[0]:.0f}, {tokke_xy[1]:.0f})")

    reskjem_xy = latlon_to_utm33(59.54606, 9.09701)
    network.add("Bus", "Reskjem_420", v_nom=420.0, x=reskjem_xy[0], y=reskjem_xy[1])
    print(f"  Added Reskjem_420 @ ({reskjem_xy[0]:.0f}, {reskjem_xy[1]:.0f})")

    songa_xy = (network.buses.loc['Songa', 'x'], network.buses.loc['Songa', 'y'])
    network.add("Bus", "Songa_420", v_nom=420.0, x=songa_xy[0], y=songa_xy[1])
    print(f"  Added Songa_420 @ ({songa_xy[0]:.0f}, {songa_xy[1]:.0f})")

    flesaker_xy = (network.buses.loc['EXT_Flesaker', 'x'],
                   network.buses.loc['EXT_Flesaker', 'y'])
    network.add("Bus", "EXT_Eiker_420", v_nom=420.0,
                x=flesaker_xy[0], y=flesaker_xy[1])
    print(f"  Added EXT_Eiker_420 @ ({flesaker_xy[0]:.0f}, {flesaker_xy[1]:.0f})")

    # --- 2. Flip v_nom on buses with no excluded 300 kV lines ---
    print("\n-- Flip bus voltages 300 -> 420 --")
    for b in ['EXT_Kvanndal', 'Kjela', 'Flatin', 'Vemorktoppen_300']:
        flip_bus_voltage(network, b, 420.0)

    # --- 3. Remove old lines that are being replaced by reroutes ---
    print("\n-- Remove superseded 300 kV lines --")
    remove_line(network, 'Tokke - Førre')
    remove_line(network, 'Tokke_Flesaker_300')
    remove_line(network, 'T_Flatin - Rød')

    # --- 4. Upgrade existing 300 kV lines to 420 kV (in place) ---
    print("\n-- Upgrade 300 kV lines in place --")
    # Tokke side moves to Tokke_420, Flatin already flipped
    upgrade_line_to_420(network, 'Tokke - T_Flatin (Rød)', new_bus0='Tokke_420')
    # Kvanndal-Kjela corridor (both buses flipped, just upgrade params)
    upgrade_line_to_420(network, 'Kvanndal - Songa (T Nystøyl)')
    # Kjela - Songa: Songa side moves to Songa_420
    upgrade_line_to_420(network, 'Kvanndal (T Nystøyl) - Songa',
                        new_bus1='Songa_420')
    # Songa - Vemorktoppen: Songa side moves to Songa_420
    upgrade_line_to_420(network, 'Songa - Vemorktoppen', new_bus0='Songa_420')
    # Vemorktoppen - Flesaker: Flesaker end moves to new EXT_Eiker_420
    upgrade_line_to_420(network, 'Vemorktoppen - Flesaker',
                        new_bus1='EXT_Eiker_420')

    # --- 5. Add new 420 kV lines (Reskjem corridor + Holen reroute) ---
    print("\n-- Add new 420 kV lines --")
    add_420_line(network, 'Holen_Tokke_420_future',
                 bus0='EXT_Holen', bus1='Tokke_420')
    add_420_line(network, 'Tokke_Reskjem_420_future',
                 bus0='Tokke_420', bus1='Reskjem_420')
    add_420_line(network, 'Reskjem_Eiker_420_future',
                 bus0='Reskjem_420', bus1='EXT_Eiker_420')
    add_420_line(network, 'Flatin_Reskjem_420_future',
                 bus0='Flatin', bus1='Reskjem_420')
    add_420_line(network, 'Reskjem_Rød_420_future',
                 bus0='Reskjem_420', bus1='Rød_420')

    # --- 6. Remove now-dead external buses ---
    print("\n-- Remove dead buses --")
    remove_bus(network, 'EXT_Førre')
    remove_bus(network, 'EXT_Flesaker')

    # --- 7. Tokke 300/420 transformer ---
    # Without this the Tokke/Eidsborg/Vinje/Songa 300 kV chain becomes an
    # isolated island and ~4 TWh of hydro gets stranded.
    print("\n-- Add Tokke 420/300 transformer --")
    network.add(
        "Link", "TR_Tokke_420_300",
        bus0="Tokke_420", bus1="Tokke",
        p_nom=1000.0, p_min_pu=-1.0, efficiency=1.0,
    )
    print("  Added link TR_Tokke_420_300 (1000 MVA)")

    # --- 8. Reskjem 420/132 transformer + 132 kV line to TINNESGATA ---
    # Statnett's planned Reskjem station includes a 420 -> 132 kV step-down
    # that feeds into the East-Telemark 132 kV regional grid (Hjartdal -
    # Kongsberg - Skien corridor, via TINNESGATA). This is the planned
    # mitigation for the ~420 MW production vs 120 MW load imbalance
    # documented in Lede's area plan.
    #
    # Physical topology: Reskjem_132 bus co-located with Reskjem_420,
    # a 1000 MVA 420/132 transformer link, and a ~10 km 132 kV line
    # from Reskjem_132 to TINNESGATA.
    print("\n-- Add Reskjem 420/132 station + line to TINNESGATA --")
    network.add("Bus", "Reskjem_132", v_nom=132.0,
                x=network.buses.at['Reskjem_420', 'x'],
                y=network.buses.at['Reskjem_420', 'y'])
    print("  Added bus Reskjem_132")

    network.add(
        "Link", "TR_Reskjem_420_132",
        bus0="Reskjem_420", bus1="Reskjem_132",
        p_nom=400.0, p_min_pu=-1.0, efficiency=1.0,
    )
    print("  Added link TR_Reskjem_420_132 (400 MVA)")

    # 132 kV line Reskjem_132 - TINNESGATA, params taken from
    # TelemarkNetworkTopology.LINE_PARAMS (132 kV) so the 3x regional-
    # impedance calibration there flows through here too.
    from TelemarkNetworkTopology import LINE_PARAMS
    LINE_132_R_PER_KM = LINE_PARAMS[132]['r_per_km']
    LINE_132_X_PER_KM = LINE_PARAMS[132]['x_per_km']
    LINE_132_S_NOM = LINE_PARAMS[132]['s_nom']
    x0, y0 = network.buses.loc['Reskjem_132', ['x', 'y']]
    x1, y1 = network.buses.loc['TINNESGATA', ['x', 'y']]
    length_km = math.hypot(x1 - x0, y1 - y0) / 1000.0
    network.add(
        "Line", "Reskjem_TINNESGATA_132_future",
        bus0="Reskjem_132", bus1="TINNESGATA",
        r=LINE_132_R_PER_KM * length_km,
        x=LINE_132_X_PER_KM * length_km,
        s_nom=LINE_132_S_NOM,
        length=length_km,
        v_nom=132.0,
    )
    print(f"  Added 132 kV line Reskjem_TINNESGATA_132_future ({length_km:.1f} km)")


def upgrade_grenland_420kv_corridor(network):
    """
    Upgrade the Grenland 300 kV corridor to 420 kV and add a second
    420 kV line Bamble <-> Arendal parallel to the existing one.

    - Add Porsgrunn_420 (co-located with existing Porsgrunn_300)
    - Flip EXT_Tveiten 300 -> 420 (only one 300 kV line terminates there)
    - Upgrade `Rød - Porsgrunn`  -> Rød_420 / Porsgrunn_420
    - Upgrade `Rod_Tveiten_300`  -> Rød_420 / EXT_Tveiten (flipped)
    - Upgrade `Bamble_Porsgrunn_300` -> Bamble (420) / Porsgrunn_420
    - Add parallel 420 kV line Bamble <-> EXT_Arendal
      (same length as existing `Arendal - Bamble`)

    Porsgrunn 300/420 transformer link omitted for now — Porsgrunn_300
    still reaches the rest of the grid via its Porsgrunn_132 transformer.
    """
    print("\n" + "=" * 60)
    print("UPGRADE: Grenland 420 kV corridor + 2nd Arendal-Bamble line")
    print("=" * 60)

    # --- New 420 kV bus at Porsgrunn ---
    print("\n-- New 420 kV bus --")
    pg_xy = (network.buses.loc['Porsgrunn_300', 'x'],
             network.buses.loc['Porsgrunn_300', 'y'])
    network.add("Bus", "Porsgrunn_420", v_nom=420.0, x=pg_xy[0], y=pg_xy[1])
    print(f"  Added Porsgrunn_420 @ ({pg_xy[0]:.0f}, {pg_xy[1]:.0f})")

    # --- Flip EXT_Tveiten (only upgraded line terminates there) ---
    print("\n-- Flip bus voltage 300 -> 420 --")
    flip_bus_voltage(network, 'EXT_Tveiten', 420.0)

    # --- Upgrade existing 300 kV lines in place ---
    print("\n-- Upgrade 300 kV lines in place --")
    upgrade_line_to_420(network, 'Rød - Porsgrunn',
                        new_bus0='Rød_420', new_bus1='Porsgrunn_420')
    upgrade_line_to_420(network, 'Rod_Tveiten_300', new_bus0='Rød_420')
    upgrade_line_to_420(network, 'Bamble_Porsgrunn_300',
                        new_bus0='Bamble', new_bus1='Porsgrunn_420')

    # --- 2nd 420 kV line Bamble <-> Arendal (parallel to existing) ---
    print("\n-- Add parallel 420 kV line --")
    existing = 'Arendal - Bamble'
    if existing in network.lines.index:
        length_km = float(network.lines.at[existing, 'length'])
    else:
        print(f"  WARNING: reference line '{existing}' missing; using euclidean")
        x0 = network.buses.loc['EXT_Arendal', 'x']
        y0 = network.buses.loc['EXT_Arendal', 'y']
        x1 = network.buses.loc['Bamble', 'x']
        y1 = network.buses.loc['Bamble', 'y']
        length_km = math.hypot(x1 - x0, y1 - y0) / 1000.0
    network.add(
        "Line", "Arendal_Bamble_420_future_parallel",
        bus0='EXT_Arendal', bus1='Bamble',
        r=LINE_420_R_PER_KM * length_km,
        x=LINE_420_X_PER_KM * length_km,
        s_nom=LINE_420_S_NOM,
        length=length_km,
        v_nom=420.0,
    )
    print(f"  Added 420 kV line: Arendal_Bamble_420_future_parallel  "
          f"({length_km:.1f} km)")

    # --- Inner Grenland 300 kV cables → 420 kV ---
    # `Porsgrunn - Herøya` and `Heroy_Heroya3_cable` are the last 300 kV
    # lines left in the Grenland area after the upstream corridor upgrade.
    # Statnett hasn't published an explicit plan to upgrade them, but it
    # is the only physically consistent assumption — once everything else
    # in the area is at 420 kV, leaving these two short cables at 300 kV
    # makes little operational sense.
    print("\n-- Upgrade inner Grenland 300 kV cables to 420 kV --")
    flip_bus_voltage(network, 'Herøy_300', 420.0)
    flip_bus_voltage(network, 'Herøya_3_300', 420.0)
    upgrade_line_to_420(network, 'Porsgrunn - Herøya',
                        new_bus0='Porsgrunn_420', new_bus1='Herøy_300')
    upgrade_line_to_420(network, 'Heroy_Heroya3_cable')

    # --- Collapse Porsgrunn 300 kV bus into a direct 420/132 transformer ---
    # After moving Porsgrunn-Herøya up to 420 kV, Porsgrunn_300 has no
    # 300 kV lines connected — leaving a chained 420/300/132 transformer
    # path with nothing in between. Replace with a single 420/132 link at
    # the same capacity as the original 300/132 transformer.
    print("\n-- Collapse Porsgrunn 300 kV bus → direct 420/132 transformer --")
    pg_capacity = network.links.at['TR_Porsgrunn_300_132', 'p_nom']
    network.remove("Link", "TR_Porsgrunn_300_132")
    network.remove("Bus", "Porsgrunn_300")
    network.add(
        "Link", "TR_Porsgrunn_420_132",
        bus0="Porsgrunn_420", bus1="Porsgrunn_132",
        p_nom=pg_capacity, p_min_pu=-1.0, efficiency=1.0,
    )
    print(f"  Removed: TR_Porsgrunn_300_132, Bus Porsgrunn_300")
    print(f"  Added: TR_Porsgrunn_420_132 ({pg_capacity:.0f} MVA)")

    # --- Rename Herøya_3 transformer for consistency ---
    # Herøya_3_300 is now at 420 kV (with the 420 kV Heroy_Heroya3 cable
    # connected), so the transformer name is stale. Same physics, new name.
    heroya3_cap = network.links.at['TR_Herøya_3_300_132', 'p_nom']
    network.remove("Link", "TR_Herøya_3_300_132")
    network.add(
        "Link", "TR_Herøya_3_420_132",
        bus0="Herøya_3_300", bus1="Herøya_3_132",
        p_nom=heroya3_cap, p_min_pu=-1.0, efficiency=1.0,
    )
    print(f"  Renamed: TR_Herøya_3_300_132 → TR_Herøya_3_420_132 ({heroya3_cap:.0f} MVA)")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("TELEMARK POWER GRID - STATNETT FUTURE GRID")
    print("=" * 60)

    print(f"\nLoading base network from {LOADED_NETWORK_DIR}")
    network = pypsa.Network()
    network.import_from_csv_folder(str(LOADED_NETWORK_DIR))
    print(f"  Buses: {len(network.buses)}, Lines: {len(network.lines)}, "
          f"Links: {len(network.links)}, Generators: {len(network.generators)}")

    upgrade_statnett_future_grid(network)
    upgrade_grenland_420kv_corridor(network)

    # Clean up dead 300 kV stubs left by reroutes/upgrades
    print("\n-- Remove dead 300 kV stubs --")
    for stub in ('Rød_300', 'Hovholt_300', 'Bamble_300'):
        remove_bus(network, stub)

    print(f"\n  Buses: {len(network.buses)}, Lines: {len(network.lines)}, "
          f"Links: {len(network.links)}, Generators: {len(network.generators)}")

    print(f"\nExporting future network to {FUTURE_NETWORK_DIR}")
    FUTURE_NETWORK_DIR.mkdir(parents=True, exist_ok=True)
    network.export_to_csv_folder(str(FUTURE_NETWORK_DIR))

    # Interactive HTML maps — must run AFTER CSV export because
    # export_interactive_maps mutates bus coords from UTM33 to lat/lon.
    export_interactive_maps(network, name_suffix="_future")

    print("\n" + "=" * 60)
    print("FUTURE GRID EXPORTED")
    print("=" * 60)

    return network


if __name__ == "__main__":
    network = main()
