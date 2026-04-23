# Telemark Power Grid — PyPSA Model

A PyPSA-based power system model of the Telemark region in Norway, investigating nuclear energy integration pathways for increasing baseload demand.

## Overview

This project models the transmission (420/300 kV) and regional (132/66 kV) power grid in Telemark county using [PyPSA](https://pypsa.org/). The model runs hourly optimal power flow (8,784 hours) across four scenarios to evaluate how nuclear energy could support growing electricity demand in the Grenland area.

[View interactive map (download and open in browser)](telemark_interactive_detail.html)

![Telemark power grid network topology](scripts/telemark_grid_map.png)

### Key results

| Scenario | Demand (GWh) | Hydro (GWh) | Nuclear (GWh) | Solar (GWh) | Net Import (GWh) | Import share |
|----------|-------------|-------------|---------------|-------------|-------------------|-------------|
| Base case | 5,479 | 13,672 | 0 | 47 | -8,240 (export) | 6.5% |
| Increased demand | 17,820 | 13,674 | 0 | 47 | +4,099 | 24.2% |
| Co-located SMRs | 17,820 | 13,672 | 4,508 | 47 | -407 (export) | 11.7% |
| Large nuclear | 17,820 | 13,674 | 7,511 | 47 | -3,412 (export) | 9.1% |

Hydro production (13,672 GWh) matches the reported 2024 Telemark production (~13,550 GWh) within 1%.

### Future grid (Statnett 420 kV upgrades)

[View interactive future grid map (download and open in browser)](telemark_interactive_detail_future.html)

![Telemark future grid network topology](scripts/telemark_grid_map_future.png)

Energy balances on the future grid are **essentially identical** to the current grid — transmission capacity is not the binding constraint on total dispatch in either case, so hydro output, nuclear output, imports and exports match across all four scenarios within rounding. The effect of the 420 kV upgrades shows up instead as congestion relief: roughly 5–10 fewer lines sit above 80% mean loading in every scenario.

| Scenario | Lines stressed (>80% mean) — current | Lines stressed (>80% mean) — future |
|----------|-------------------------------------:|------------------------------------:|
| Base case | 24 | 19 |
| Increased demand | 27 | 17 |
| Co-located SMRs | 25 | 16 |
| Large nuclear | 26 | 16 |

**Note on model scope:** external grid connections are represented as price-taking boundary generators in their respective Nord Pool bidding zones (NO1 or NO2), with hourly day-ahead prices from ENTSO-E driving import/export behaviour. This captures the NO1↔NO2 price spread that pushes power across Telemark's 420 kV spine toward Oslo-area load and the HVDC interconnectors (NSL, NordLink, Skagerrak), but the model still only optimises Telemark's local balance — it does not co-optimise the surrounding Nordic system.

Four external buses that tie into hydro-rich NO2 areas to the north-west (Rjukan/Kvilldal, Kvanndal, Førre, Holen) are modelled as **import-only**. In reality these corridors feed into the Ulla-Førre, Sira-Kvina and Otra/Setesdalen hydro complexes, which already export power themselves and cannot realistically absorb Telemark's surplus. A uniform-price model without representation of NO2-internal congestion would otherwise use these lines as unlimited sinks, saturating them at full capacity year-round. Blocking export on these four buses removes ~38 TWh/yr of fictitious annual export. All other external connections remain bi-directional. This is a documented simplification standing in for hourly congestion internal to NO2. Statnett's planned 420 kV upgrades are driven partly by transit need, so the congestion relief reported above should be read as a lower bound on the transmission value of the upgrades.

## Model components

- **85 buses** across 4 voltage levels (420, 300, 132, 66 kV)
- **108 overhead lines and cables** totalling ~2,000 km
- **11 transformer links** connecting voltage levels
- **120 hydro generators** (2,685.7 MW) with hourly availability profiles
- **2 solar generators** (48 MW) with hourly irradiance profiles
- **13 external grid connections** for power exchange (4 import-only, 9 bi-directional)
- **145 hourly load profiles** from real 2024 municipal consumption data (5,479 GWh)

## Scenarios

1. **Base case** — Current 2024 demand with existing hydro + solar generation
2. **Increased demand** — Porsgrunn industry ×4.12, Bamble industry ×2.16, datacenter 840 MW (80% CF) at Gromstul
3. **Co-located SMRs** — Increased demand + 2×300 MW SMR at Herøya and Gromstul (90% CF, 34-day planned outage)
4. **Large nuclear** — Increased demand + 1000 MW conventional nuclear at Grenland 420 kV (90% CF, 34-day planned outage)

## Project structure

```
Telemark_Model/
├── .gitignore
├── README.md
├── data/                                    # Raw data (NVE, Kartverket, EnergyPLAN)
│   ├── Transformatorstasjoner.csv
│   ├── Transmisjonsnett luftledning.csv/.shp
│   ├── Regionalnett luftledning.csv/.shp
│   ├── Vannkraftverk.csv/.shp
│   ├── Solkraft_konsesjonsbehandling.csv/.shp
│   ├── Kommunegrense_N250.csv/.shp
│   ├── consumption_norway.csv              # Hourly consumption (not in git)
│   ├── hydro_availability.txt              # Hourly hydro availability (0-1)
│   ├── solar_availability.txt              # Hourly solar availability (0-1)
│   └── GUI_ENERGY_PRICES_*.csv            # Hourly NO1/NO2 day-ahead spot prices (ENTSO-E)
├── scripts/
│   ├── TelemarkNetworkTopology.py          # Phase 1: Build network topology
│   ├── TelemarkLoadAssignment.py           # Phase 2: Assign loads + availability profiles
│   ├── TelemarkStatnettFutureGrid.py       # Phase 2b: Apply Statnett future 420 kV upgrades
│   ├── TelemarkScenarios.py                # Phase 3: Define demand/generation scenarios
│   ├── TelemarkAnalysis.py                 # Phase 4: Run OPF + produce results
│   ├── TelemarkTopologyPlotting.py         # Static topology plots (current + future)
│   ├── TelemarkResultsPlotting.py          # Dispatch, import/export, and line loading plots
│   └── TelemarkBusPiePlot.py               # Network map with generation/demand pie charts
├── telemark_pypsa_export/                  # Exported network topology
├── telemark_loaded_network/                # Current grid with loads + profiles
├── telemark_loaded_network_future/         # Future (Statnett) grid with loads + profiles
├── telemark_interactive_overview.html      # Interactive map (overview zoom)
├── telemark_interactive_detail.html        # Interactive map (detail zoom)
├── scenarios/                              # Scenario network variants
│   ├── 1_base/                             #   Current grid scenarios
│   ├── 2_increased_demand/
│   ├── 3_colocated_smr/
│   ├── 4_large_nuclear/
│   └── future/                             #   Future grid scenarios
│       ├── 1_base/
│       ├── 2_increased_demand/
│       ├── 3_colocated_smr/
│       └── 4_large_nuclear/
└── results/                                # Current-grid analysis outputs
    ├── plots/                              # Dispatch, line loading, import/export plots
    ├── tables/                             # Scenario comparison CSV
    └── futureGrid/                         # Future-grid analysis outputs (same layout)
```

## Workflow

Scripts run in sequence — each builds on the previous output. The pipeline supports both the **current grid** and the **Statnett future grid** (planned 420 kV upgrades). Output paths are separated so the two never overwrite each other.

### Phase 1 — Build the base network (run once)

1. **TelemarkNetworkTopology.py** — Parses NVE shapefiles/CSVs, builds the PyPSA network → `telemark_pypsa_export/`
2. **TelemarkLoadAssignment.py** — Adds 2024 hourly municipal loads + hydro/solar availability profiles + zonal NO1/NO2 spot prices (external buses mapped to their Nord Pool zone), exports interactive HTML maps → `telemark_loaded_network/`

### Phase 2a — Current grid pipeline

3. **TelemarkScenarios.py** — Prompts for grid, pick **c** (current) → `scenarios/{1_base,…}/`
4. **TelemarkAnalysis.py** — Prompts for grid, pick **c** → `results/` (CSVs + summary tables)
5. **TelemarkResultsPlotting.py** — Generates dispatch / line loading / congestion plots from `results/`
6. **TelemarkBusPiePlot.py** — Generates network maps with generation/demand pie charts per bus

### Phase 2b — Statnett future grid pipeline

3. **TelemarkStatnettFutureGrid.py** — Applies Statnett's planned 420 kV upgrades to the loaded network → `telemark_loaded_network_future/`
4. **TelemarkScenarios.py** — Pick **f** (future) → `scenarios/future/{1_base,…}/`
5. **TelemarkAnalysis.py** — Pick **f** → `results/futureGrid/` (completely separate from current-grid results)
6. Plotting scripts can then be pointed at `results/futureGrid/` for the future-grid results.

### Topology plots

**TelemarkTopologyPlotting.py** plots the current grid (`telemark_grid_map.png` + zoom maps) and, if `telemark_loaded_network_future/` exists, also plots the future grid as `telemark_grid_map_future.png`.

## Data sources

- **Grid infrastructure**: [NVE Nedlastingsløsning](https://nedlasting.nve.no/) — transformer stations, overhead lines
- **Power plants**: NVE — hydro and solar plant registry
- **Boundaries**: Kartverket — kommune borders (N250)
- **Consumption**: Hourly municipal data per group (households, industry, business)
- **Availability profiles**: Hourly hydro profile from Elhub and hourly solar profile from PVGIS
- **Marginal costs**: Technology cost assumptions from Frew et al. (2025), [SSRN 6467238](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6467238)
- **Electricity spot prices**: Hourly NO1 and NO2 day-ahead prices for 2024 from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) — each external bus is assigned the price of its Nord Pool bidding zone (Sylling/Hasle/Flesaker/Eiker/Skollenborg → NO1, all others → NO2)

## Load distribution

- **Industry in Porsgrunn** → Split across Herøya_3_300 (30%), Herøya_2a_132 (20%), Roligheten_132 (20%), Herøya_2b_132 (15%), Herøya_1_132 (15%)
- **Industry in Bamble** → Split 50/50 between RØNNINGEN and Brevik
- **Households and business** → Distributed evenly across buses in each kommune
- **Datacenter at Gromstul** → 840 MW nameplate at 80% utilisation (672 MW)
- Manual underground cable connections: Opdalen–Sørtveit, Herøy–Herøya 3 (300 kV), Herøy–Herøya 1 (132 kV), Knardalstrand–Herøya 1, Knardalstrand–Roligheten, Roligheten–Herøya 2a, Brevik–Brevik_24kV, Moflata–Århus
- Herøy is a cable transition substation (no loads) — overhead lines from Porsgrunn transition to underground cables to Herøya 1 (132 kV) and Herøya 3 (300 kV)
- Mår switching station (132 kV) added near Rjukan — all local hydro generators connect here
- Såheim transformer station separated from Hydro Rjukan Næringspark (1 km apart)
- Frøystul transformer station (132 kV) added, connected to Såheim (15 km)
- Eika–Lio 66 kV corridor split into 5 segments via Kolltveit, Kviteseid, Osen, Åmdal
- Voll/Bolvik area line corrections: Bolvik–Rafnes rerouted to Rønningen, Knardalstrand–Rafnes rerouted to Knardalstrand–Rønningen
- Future grid only: Statnett's planned **Reskjem 420/132 kV station** added (bus + 400 MVA transformer + 132 kV line to TINNESGATA) to relieve the Notodden-area 132 kV network ahead of the Gromstul datacenter load

## Requirements

- Python 3.9+
- PyPSA, pandas, numpy, matplotlib, pydeck (for interactive maps)

```bash
mamba install pypsa pandas numpy matplotlib pydeck
```

## Author

Daniel James Whiting — Master's Thesis, University of South-Eastern Norway, 2026
