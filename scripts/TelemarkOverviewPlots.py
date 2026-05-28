"""
Overview plots for the "Telemark power system" section of the thesis.
Reads NVE input data in `data/` directly - the PyPSA network does not
need to be built.

Plots:
  1. Hydro distribution: operational hydro plants as light-blue circles
     sized by installed capacity, over kommune boundaries.
  2. Municipal consumption mix: 2024 annual electricity consumption by
     kommune as pie charts (Households / Business / Industry), pie area
     sized by total consumption with total GWh annotated.

Output: results/plots/
"""

from pathlib import Path
import csv

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

from TelemarkTopologyPlotting import utm33_to_latlon, read_shp
from PyPSA_results import load_kommune_polys

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "results" / "plots"

HYDRO_CSV = DATA_DIR / "Vannkraftverk.csv"
HYDRO_SHP = DATA_DIR / "Vannkraftverk.shp"
CONSUMPTION_CSV = DATA_DIR / "consumption_norway.csv"

TELEMARK_MUNICIPALITIES = [
    "Bamble", "Drangedal", "Fyresdal", "Hjartdal", "Kragerø",
    "Kviteseid", "Midt-Telemark", "Nissedal", "Nome", "Notodden",
    "Porsgrunn", "Seljord", "Siljan", "Skien", "Tinn",
    "Tokke", "Vinje",
]

GROUP_COLORS = {
    "Private":  "#5B9BD5",
    "Business": "#ED7D31",
    "Industry": "#7030A0",
}
GROUP_LABELS = {
    "Private":  "Households",
    "Business": "Business",
    "Industry": "Industry",
}
GROUP_ORDER = ["Private", "Business", "Industry"]


def load_telemark_hydro_plants():
    """Load operational hydro plants located in Telemark fylke."""
    rows = []
    with open(HYDRO_CSV, 'r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            try:
                mw = float(r.get('ytelse_MW', 0) or 0)
            except ValueError:
                mw = 0.0
            rows.append({
                'name':      r.get('vannkrv', '').strip(),
                'status':    r.get('status', '').strip(),
                'fylke':     r.get('fylkeNavn', '').strip(),
                'kommune':   r.get('kommNavn', '').strip(),
                'capacity_mw': mw,
            })

    geoms = read_shp(HYDRO_SHP)
    for i, r in enumerate(rows):
        if i < len(geoms) and geoms[i] is not None and geoms[i]['type'] == 'Point':
            r['x_utm'] = geoms[i]['x']
            r['y_utm'] = geoms[i]['y']
        else:
            r['x_utm'] = None
            r['y_utm'] = None

    plants = []
    for r in rows:
        if r['status'] != 'Drift':
            continue
        if r['fylke'] != 'Telemark':
            continue
        if r['capacity_mw'] <= 0:
            continue
        if r['x_utm'] is None or r['y_utm'] is None:
            continue
        lat, lon = utm33_to_latlon(r['x_utm'], r['y_utm'])
        r['lat'] = lat
        r['lon'] = lon
        plants.append(r)
    return plants


def plot_hydro_distribution(out_path: Path) -> None:
    plants = load_telemark_hydro_plants()
    kommune_polys = load_kommune_polys()

    caps = np.array([p['capacity_mw'] for p in plants])
    lats = np.array([p['lat'] for p in plants])
    lons = np.array([p['lon'] for p in plants])
    print(f"  {len(plants)} operational hydro plants in Telemark "
          f"(total {caps.sum():.0f} MW)")

    # Marker area proportional to capacity (s in scatter is area in points^2).
    # 1 MW -> 2 pt^2 keeps small plants visible and 500 MW plants readable.
    size_scale = 2.0
    sizes = size_scale * caps

    fig, ax = plt.subplots(figsize=(9, 10))
    ax.set_facecolor('#FAFAFA')

    mean_lat = float(np.mean([np.mean(km['lats']) for km in kommune_polys]))
    ax.set_aspect(1.0 / np.cos(np.deg2rad(mean_lat)))

    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'],
                color='#ECECEC', edgecolor='#B0B0B0',
                linewidth=0.6, zorder=1)
        ax.text(np.mean(km['lons']), np.mean(km['lats']), km['name'],
                fontsize=6, ha='center', va='center',
                color='#8A8A8A', fontstyle='italic', zorder=2)

    ax.scatter(lons, lats, s=sizes,
               facecolor='#6AB0D6', edgecolor='#1F4E79',
               linewidth=0.6, alpha=0.75, zorder=4)

    legend_caps = [10, 50, 200, 500]
    handles = [
        mlines.Line2D([], [], linestyle='',
                      marker='o', markersize=np.sqrt(size_scale * c),
                      markerfacecolor='#6AB0D6',
                      markeredgecolor='#1F4E79',
                      markeredgewidth=0.6, alpha=0.75,
                      label=f'{c} MW')
        for c in legend_caps
    ]
    ax.legend(handles=handles, title='Installed capacity',
              loc='lower left', frameon=True, framealpha=0.95,
              edgecolor='#CCCCCC', fontsize=11, title_fontsize=12,
              labelspacing=1.8, borderpad=1.3, handletextpad=1.2)

    ax.set_title(
        'Hydro power distribution in Telemark',
        fontsize=12, fontweight='bold', pad=10,
    )
    ax.set_xlabel('Longitude', fontsize=9)
    ax.set_ylabel('Latitude', fontsize=9)
    ax.tick_params(labelsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved:{out_path.relative_to(BASE_DIR)}")


BUSES_CSV = BASE_DIR / "telemark_pypsa_export" / "buses.csv"

NUCLEAR_SCENARIOS = {
    "large": {
        "title":    "Large nuclear plant location in Telemark",
        "outfile":  "telemark_nuclear_large.png",
        "sites": [
            {"label": "Large nuclear (Rød)", "bus": "Rød_420", "capacity_mw": 1000.0},
        ],
    },
    "smr": {
        "title":    "Co-located SMR locations in Telemark",
        "outfile":  "telemark_nuclear_smr.png",
        "sites": [
            {"label": "SMR Herøya",     "bus": "Herøya_3_132",                   "capacity_mw": 300.0},
            {"label": "SMR Datacenter", "bus": "Gromstul_132",                   "capacity_mw": 300.0},
            {"label": "SMR Bamble",     "bus": "RØNNINGEN_TRANSFORMATORSTASJON", "capacity_mw": 300.0},
        ],
    },
}


def load_nuclear_sites(scenario_key: str):
    """Return nuclear sites for a scenario with lat/lon resolved from buses.csv."""
    buses = pd.read_csv(BUSES_CSV)
    bus_xy = {row["name"]: (row["x"], row["y"]) for _, row in buses.iterrows()}

    sites = []
    for s in NUCLEAR_SCENARIOS[scenario_key]["sites"]:
        x, y = bus_xy[s["bus"]]
        lat, lon = utm33_to_latlon(x, y)
        sites.append({**s, "lat": lat, "lon": lon})
    return sites


def plot_nuclear_distribution(scenario_key: str, out_path: Path) -> None:
    cfg = NUCLEAR_SCENARIOS[scenario_key]
    sites = load_nuclear_sites(scenario_key)
    hydro_plants = load_telemark_hydro_plants()
    kommune_polys = load_kommune_polys()

    size_scale = 2.0  # match hydro plot

    fig, ax = plt.subplots(figsize=(9, 10))
    ax.set_facecolor('#FAFAFA')

    mean_lat = float(np.mean([np.mean(km['lats']) for km in kommune_polys]))
    ax.set_aspect(1.0 / np.cos(np.deg2rad(mean_lat)))

    for km in kommune_polys:
        ax.fill(km['lons'], km['lats'],
                color='#ECECEC', edgecolor='#B0B0B0',
                linewidth=0.6, zorder=1)
        ax.text(np.mean(km['lons']), np.mean(km['lats']), km['name'],
                fontsize=6, ha='center', va='center',
                color='#8A8A8A', fontstyle='italic', zorder=2)

    h_caps = np.array([p['capacity_mw'] for p in hydro_plants])
    h_lats = np.array([p['lat'] for p in hydro_plants])
    h_lons = np.array([p['lon'] for p in hydro_plants])
    ax.scatter(h_lons, h_lats, s=size_scale * h_caps,
               facecolor='#6AB0D6', edgecolor='#1F4E79',
               linewidth=0.6, alpha=0.45, zorder=3)

    n_caps = np.array([s['capacity_mw'] for s in sites])
    n_lats = np.array([s['lat'] for s in sites])
    n_lons = np.array([s['lon'] for s in sites])
    ax.scatter(n_lons, n_lats, s=size_scale * n_caps,
               facecolor='#B19CD9', edgecolor='#4B2A82',
               linewidth=0.8, alpha=0.9, zorder=5)

    legend_caps = [300, 1000]
    nuclear_handles = [
        mlines.Line2D([], [], linestyle='',
                      marker='o', markersize=np.sqrt(size_scale * c),
                      markerfacecolor='#B19CD9',
                      markeredgecolor='#4B2A82',
                      markeredgewidth=0.8, alpha=0.9,
                      label=f'{c} MW (nuclear)')
        for c in legend_caps
    ]
    hydro_handle = mlines.Line2D(
        [], [], linestyle='', marker='o',
        markersize=np.sqrt(size_scale * 200),
        markerfacecolor='#6AB0D6', markeredgecolor='#1F4E79',
        markeredgewidth=0.6, alpha=0.45,
        label='Hydro (e.g. 200 MW)',
    )
    ax.legend(handles=[hydro_handle] + nuclear_handles,
              title='Installed capacity',
              loc='lower left', frameon=True, framealpha=0.95,
              edgecolor='#CCCCCC', fontsize=11, title_fontsize=12,
              labelspacing=3.2, borderpad=1.4, handletextpad=1.2)

    ax.set_title(cfg["title"], fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel('Longitude', fontsize=9)
    ax.set_ylabel('Latitude', fontsize=9)
    ax.tick_params(labelsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved:{out_path.relative_to(BASE_DIR)}")


def load_telemark_consumption_2024():
    """Aggregate 2024 annual consumption per Telemark kommune and group (GWh)."""
    start = pd.Timestamp("2024-01-01", tz="UTC")
    end   = pd.Timestamp("2025-01-01", tz="UTC")

    agg = {}  # (municipality, group) -> kWh
    usecols = ["START_TIME", "MUNICIPALITY", "CONSUMPTION_GROUP", "VOLUME_KWH"]
    for chunk in pd.read_csv(CONSUMPTION_CSV, usecols=usecols, chunksize=1_000_000):
        chunk = chunk[chunk["MUNICIPALITY"].isin(TELEMARK_MUNICIPALITIES)]
        if chunk.empty:
            continue
        ts = pd.to_datetime(chunk["START_TIME"], utc=True, errors="coerce")
        mask = (ts >= start) & (ts < end)
        chunk = chunk[mask]
        if chunk.empty:
            continue
        grouped = chunk.groupby(["MUNICIPALITY", "CONSUMPTION_GROUP"])["VOLUME_KWH"].sum()
        for key, val in grouped.items():
            agg[key] = agg.get(key, 0.0) + float(val)

    rows = []
    for (km, group), kwh in agg.items():
        rows.append({"kommune": km, "group": group, "gwh": kwh / 1e6})
    df = pd.DataFrame(rows)
    return df.pivot(index="kommune", columns="group", values="gwh").fillna(0.0)


def _kommune_centroids(kommune_polys):
    """Return {name: (lat, lon)} using simple mean of polygon vertices."""
    out = {}
    for km in kommune_polys:
        out[km["name"]] = (float(np.mean(km["lats"])), float(np.mean(km["lons"])))
    return out


def _draw_pie(ax, center_lon, center_lat, r_lat, lon_correction,
              values, colors):
    """Draw a pie chart as filled wedges in data coordinates.

    r_lat is the pie radius in degrees of latitude; the x-radius is scaled
    by 1/cos(lat) so the pie appears circular given the map's aspect ratio.
    """
    total = float(np.sum(values))
    if total <= 0:
        return
    r_lon = r_lat / lon_correction

    theta_start = 90.0  # top of the circle
    for v, color in zip(values, colors):
        if v <= 0:
            continue
        sweep = 360.0 * v / total
        theta = np.radians(np.linspace(theta_start, theta_start - sweep, 60))
        xs = np.concatenate(([center_lon], center_lon + r_lon * np.cos(theta), [center_lon]))
        ys = np.concatenate(([center_lat], center_lat + r_lat * np.sin(theta), [center_lat]))
        ax.fill(xs, ys, facecolor=color, edgecolor="white",
                linewidth=0.5, zorder=6)
        theta_start -= sweep


def plot_consumption_pies(out_path: Path) -> None:
    print("  aggregating 2024 consumption (this reads ~2.6 GB CSV)...")
    df = load_telemark_consumption_2024()
    df["Total"] = df[GROUP_ORDER].sum(axis=1)
    df = df.sort_values("Total", ascending=False)
    print(f"  {len(df)} kommuner, total {df['Total'].sum():.0f} GWh")

    kommune_polys = load_kommune_polys()
    centroids = _kommune_centroids(kommune_polys)

    fig, ax = plt.subplots(figsize=(10, 11))
    ax.set_facecolor("#FAFAFA")

    mean_lat = float(np.mean([np.mean(km["lats"]) for km in kommune_polys]))
    lon_correction = float(np.cos(np.deg2rad(mean_lat)))
    ax.set_aspect(1.0 / lon_correction)

    label_beside_pie = {"Porsgrunn", "Skien", "Bamble"}
    for km in kommune_polys:
        ax.fill(km["lons"], km["lats"],
                color="#ECECEC", edgecolor="#B0B0B0",
                linewidth=0.6, zorder=1)
        if km["name"] in label_beside_pie:
            continue
        ax.text(np.mean(km["lons"]), np.mean(km["lats"]), km["name"],
                fontsize=6, ha="center", va="center",
                color="#8A8A8A", fontstyle="italic", zorder=2)

    max_total = float(df["Total"].max())
    R_MAX_LAT = 0.09  # degrees of latitude for the largest kommune's pie
    PIE_OFFSET_LAT = 0.0125  # lift pie center above the kommune-name label
    NO_OFFSET = label_beside_pie
    RIGHT_LABEL = {
        "Porsgrunn": ("Porsgrunn", 0.0),
        "Skien":     ("Skien",     0.0),
        "Bamble":    ("Bamble",   -0.015),
    }

    for kommune, row in df.iterrows():
        if kommune not in centroids:
            print(f"  [skip] no centroid for {kommune}")
            continue
        lat_c_base, lon_c = centroids[kommune]
        total = float(row["Total"])
        r_lat = R_MAX_LAT * np.sqrt(total / max_total)
        if kommune in NO_OFFSET:
            lat_c = lat_c_base
        else:
            lat_c = lat_c_base + PIE_OFFSET_LAT + r_lat

        _draw_pie(
            ax, lon_c, lat_c, r_lat, lon_correction,
            values=[row[g] for g in GROUP_ORDER],
            colors=[GROUP_COLORS[g] for g in GROUP_ORDER],
        )

        if kommune in RIGHT_LABEL:
            text, dy = RIGHT_LABEL[kommune]
            r_lon = r_lat / lon_correction
            ax.text(lon_c + r_lon + 0.005, lat_c + dy, text,
                    fontsize=6, ha="left", va="center",
                    color="#8A8A8A", fontstyle="italic", zorder=7)

        ax.text(lon_c, lat_c + r_lat + 0.015, f"{total:.0f} GWh",
                fontsize=7.5, fontweight="bold", ha="center", va="bottom",
                color="#212121",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.85),
                zorder=7)

    handles = [mpatches.Patch(facecolor=GROUP_COLORS[g], edgecolor="white",
                              label=GROUP_LABELS[g])
               for g in GROUP_ORDER]
    ax.legend(handles=handles, title="Consumption group",
              loc="lower left", frameon=True, framealpha=0.95,
              edgecolor="#CCCCCC", fontsize=12, title_fontsize=13,
              labelspacing=1.0, borderpad=1.3, handlelength=2.2,
              handleheight=1.6, handletextpad=1.0)

    ax.set_title(
        f"Annual electricity consumption by municipality - Telemark 2024 "
        f"({df['Total'].sum():.0f} GWh total)",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax.set_xlabel("Longitude", fontsize=9)
    ax.set_ylabel("Latitude", fontsize=9)
    ax.tick_params(labelsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved:{out_path.relative_to(BASE_DIR)}")


def main() -> None:
    print("Telemark hydro distribution")
    plot_hydro_distribution(OUT_DIR / "telemark_hydro_distribution.png")

    print("\nTelemark nuclear distribution (large)")
    plot_nuclear_distribution("large", OUT_DIR / NUCLEAR_SCENARIOS["large"]["outfile"])

    print("\nTelemark nuclear distribution (SMR)")
    plot_nuclear_distribution("smr", OUT_DIR / NUCLEAR_SCENARIOS["smr"]["outfile"])

    print("\nTelemark consumption pies (2024)")
    plot_consumption_pies(OUT_DIR / "telemark_consumption_pies_2024.png")


if __name__ == "__main__":
    main()
