# Telemark Power Grid — PyPSA Model

A PyPSA-based power system model of the Telemark region in Norway, investigating nuclear energy integration pathways and increasing baseload demand.

## Overview

This project models the transmission (420/300 kV) and regional (132/66 kV) power grid in Telemark county using [PyPSA](https://pypsa.org/). The model runs hourly linear optimal power flow (8,784 hours) across four scenarios.

[View interactive map (download and open in browser)](telemark_interactive_detail.html)

![Telemark power grid network topology](scripts/telemark_grid_map.png)

### Key results

| Scenario | Demand (GWh) | Hydro (GWh) | Nuclear (GWh) | Solar (GWh) |
|----------|-------------|-------------|---------------|-------------|
| Base case | 5,479 | 13,672 | 0 | 47 |
| Increased demand | 17,820 | 13,674 | 0 | 47 |
| Co-located SMRs | 17,820 | 13,672 | 6,934 | 47 |
| Large nuclear | 17,820 | 13,674 | 7,511 | 47 |

Hydro production (13,672 GWh) matches the reported 2024 Telemark production (~13,550 GWh) within approximately 1%.

### Future grid (Statnett 420 kV upgrades)

[View interactive future grid map (download and open in browser)](telemark_interactive_detail_future.html)

![Telemark future grid network topology](scripts/telemark_grid_map_future.png)

Energy balances on the future grid are **essentially identical** to the current grid — transmission capacity is not the binding constraint on total dispatch in either case, so hydro output, nuclear output, imports and exports match across all four scenarios within rounding. The effect of the 420 kV upgrades shows up instead as reduced line loading/congestion relief on transmission corridors.

**Note on model scope:** external grid connections are represented as price taking boundary generators in their respective Nord Pool bidding zones (NO1 or NO2), with hourly day-ahead prices from ENTSO-E driving import/export behaviour. but the model still only optimises Telemark's local balance — it does not optimise the surrounding Nordic system.

Four external buses that tie into hydro-rich NO2 areas to the north-west (Rjukan/Kvilldal, Kvanndal, Førre, Holen) are modelled as **import-only**. In reality these corridors feed into the Ulla-Førre, Sira-Kvina and Otra/Setesdalen hydro complexes, which already export power themselves and cannot realistically absorb Telemark's surplus. A uniform-price model without representation of NO2-internal congestion would otherwise use these lines as unlimited sinks, saturating them at full capacity year-round. Blocking export on these four buses removes fictitious annual export though those corridors. All other external connections remain bi-directional. This is a simplification made in model.

## Model components

- **86 buses** across 4 voltage levels (420, 300, 132, 66 kV)
- **113 overhead lines and cables** totalling ~2,180 km
- **12 transformer links** connecting voltage levels
- **120 hydro generators** (2,685.7 MW) with hourly availability profiles
- **2 solar generators** (48 MW) with hourly irradiance profiles
- **13 external grid connections** for power exchange (4 import-only, 9 bi-directional)
- **144 hourly load profiles** from real 2024 municipal consumption data (5,479 GWh)

## Scenarios

1. **Base case** — Current 2024 demand with existing hydro + solar generation
2. **Increased demand** — Porsgrunn industry ×4.12, Bamble industry ×2.16, datacenter 840 MW (80% CF) at Gromstul (Porjections taken from Norcosult report)
3. **Co-located SMRs** — Increased demand + 3×300 MW SMRs at Herøya, Gromstul and Bamble (Rønningen) with staggered 25-day planned outages (only one unit offline at a time, ~88% CF each)
4. **Large nuclear** — Increased demand + 1000 MW conventional nuclear at the Rød 420 kV transmission hub (~90% CF, 35-day planned outage)

## Project structure

```
Telemark_Model/
├── .gitignore
├── README.md
├── data/                                    # Raw data (NVE)
│   ├── Transformatorstasjoner.csv
│   ├── Transmisjonsnett luftledning.csv/.shp
│   ├── Regionalnett luftledning.csv/.shp
│   ├── Vannkraftverk.csv/.shp
│   ├── Solkraft_konsesjonsbehandling.csv/.shp
│   ├── Kommunegrense_N250.csv/.shp
│   ├── consumption_norway.csv              # Hourly consumption (not in git due to large size, can de downloaded from Elhub)
│   ├── hydro_availability.txt              # Hourly hydro availability (0-1)
│   ├── solar_availability.txt              # Hourly solar availability (0-1)
│   └── GUI_ENERGY_PRICES_*.csv             # Hourly NO1/NO2 day-ahead spot prices (ENTSO-E)
├── scripts/
│   ├── TelemarkNetworkTopology.py          # Phase 1: Build network topology
│   ├── TelemarkLoadAssignment.py           # Phase 2: Assign loads + availability profiles
│   ├── TelemarkStatnettFutureGrid.py       # Phase 2b: Apply Statnett future 420 kV upgrades
│   ├── TelemarkScenarios.py                # Phase 3: Define demand/generation scenarios
│   ├── TelemarkAnalysis.py                 # Phase 4: Run OPF + produce results
│   ├── TelemarkTopologyPlotting.py         # Static topology plots (current + future)
│   ├── TelemarkBusPiePlot.py               # Network map with generation/demand pie charts
│   ├── TelemarkOverviewPlots.py            # Hydro distribution + municipal consumption overview
│   ├── PyPSA_results.py                    # Dispatch, congestion maps, case-study snapshots, area-balance pie
│   ├── plot_dispatch_daily.py              # Daily-mean dispatch plots
│   ├── plot_hourly_ldc_appendix.py         # Hourly load-duration curves for case-study corridors
│   └── plot_smr_outage_loads.py            # SMR staggered-outage plot
├── telemark_pypsa_export/                  # Exported network topology
├── telemark_loaded_network/                # Current grid with loads + profiles
├── telemark_loaded_network_future/         # Future (Statnett) grid with loads + profiles
├── telemark_interactive_overview.html      # Interactive map (overview zoom)
├── telemark_interactive_detail.html        # Interactive map (detail zoom)
├── scenarios/                              # Scenario network variants
│   ├── 1_base/                             # Current grid scenarios
│   ├── 2_increased_demand/
│   ├── 3_colocated_smr/
│   ├── 4_large_nuclear/
│   └── future/                             # Future grid scenarios
│       ├── 1_base/
│       ├── 2_increased_demand/
│       ├── 3_colocated_smr/
│       └── 4_large_nuclear/
└── results/                                # Current-grid analysis outputs
    ├── plots/                              # Topology + data figures (consumption, hydro distribution, nuclear siting, SMR outages)
    ├── tables/                             # Scenario comparison + per-scenario line stats CSVs
    ├── hourly_ldc_appendix/                # Hourly load-duration curves for case-study corridors
    ├── thesis/                             # Dispatch, congestion maps, case-study snapshots, area-balance pie
    │   ├── area_balance/
    │   ├── case_studies/
    │   ├── congestion/
    │   ├── dispatch/
    │   └── dispatch_daily/
    └── futureGrid/                         # Future-grid analysis outputs (same layout)
        └── thesis/
            └── congestion/                 # Future-grid congestion maps
```

## Workflow

Scripts run in sequence — each builds on the previous output. The pipeline supports both the **current grid** and the **future grid** (Statnett planned upgrades). Output paths are separated so the two never overwrite each other.

### Phase 1 — Build the base network (run once)

1. **TelemarkNetworkTopology.py** — Parses NVE data, builds the PyPSA network → `telemark_pypsa_export/`
2. **TelemarkLoadAssignment.py** — Adds 2024 hourly municipal loads + hydro/solar availability profiles + zonal NO1/NO2 spot prices (external buses mapped to their Nord Pool zone), also exports interactive HTML maps → `telemark_loaded_network/`

### Phase 2a — Current grid pipeline

3. **TelemarkScenarios.py** — Prompts for grid, pick **c** (current) → `scenarios/{1_base,…}/`
4. **TelemarkAnalysis.py** — Prompts for grid, pick **c** → `results/` (CSVs)

### Phase 2b — Statnett future grid pipeline

3. **TelemarkStatnettFutureGrid.py** — Applies Statnett's planned 420 kV upgrades to the loaded network → `telemark_loaded_network_future/`
4. **TelemarkScenarios.py** — Pick **f** (future) → `scenarios/future/{1_base,…}/`
5. **TelemarkAnalysis.py** — Pick **f** → `results/futureGrid/` (completely separate from current-grid results)

## Data sources

- **Grid infrastructure**: [NVE Atlas](https://atlas.nve.no) — transformer stations, overhead lines
- **Power plants**: NVE — NVE atlas plus NVE hydro and solar plant registry
- **Boundaries**: NVE Atlas — County and municipality borders
- **Consumption**: Elhub — Hourly municipal data per group (households, industry, business)
- **Availability profiles**: Hourly hydro profile from Elhub and hourly solar profile from PVGIS
- **Marginal costs**: Technology cost assumptions from Frew et al. (2025), [SSRN 6467238](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6467238)
- **Electricity spot prices**: Hourly NO1 and NO2 day-ahead prices for 2024 from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) — each external bus is assigned the price of its Nord Pool bidding zone (Sylling/Hasle/Flesaker/Eiker/Skollenborg → NO1, all others → NO2)

## Load distribution

- **Households and business** → Distributed evenly across buses in each kommune/municipality
- **Industry in Porsgrunn** → Split across Herøya_3_132 (35%, central node through which ~95% of the peninsula is fed today per Herøya Nett conversation, April 2026), Herøya_1_132 (25%, Yara acid/fertilizer), Herøya_4_132 (20%, ammonia), Roligheten_132 (15%), Herøya_2_132 (5%, mostly retired FOII magnesium)
- **Industry in Bamble** → 100% at Rønningen transformer station in Bamble
- **Datacenter in Skien** → 840 MW nameplate at 80% utilisation (672 MW)

## Important manual modifications and underground cables added

- Herøya peninsula rebuilt to Herøya Nett's regional grid schematic (April 2026) — five 132 kV substations: Herøy (Muffe Hus, cable transition only, no loads), Herøya 1, Herøya 2, Herøya 3 (300/132 kV central node, ~95% of peninsula feed), Herøya 4
- Herøya cables: Herøy→Herøya 3 (parallel 300 kV + 132 kV), Herøya 3→Herøya 1, Herøya 3→Herøya 4, Herøya 4→Roligheten, Knardalstrand→Roligheten, Knardalstrand→Herøya 1, Knardalstrand→Herøya 2.
- Per Herøya Nett, ~95% of peninsula consumption enters via the 300 kV Porsgrunn→Herøy→Herøya 3 corridor. The four 132 kV peninsula-entry reserve cables (Porsgrunn→Muffehus, Herøy→Herøya 3 132 kV, Knardalstrand→Herøya 1, Knardalstrand→Roligheten) are capped at `s_max_pu = 0.10` (~28 MW each) so the DC OPF treats them as backup rather than routing transit through them
- Other manual underground cables: Opdalen–Sørtveit, Brevik–Brevik_24kV, Moflata–Århus
- Mår switching station (132 kV) added near Rjukan — all local hydro generators connect here
- Såheim transformer station separated from Hydro Rjukan Næringspark (1 km apart)
- Frøystul transformer station (132 kV) added, connected to Såheim (15 km)
- Eika–Lio 66 kV corridor split into 5 segments via Kolltveit, Kviteseid, Osen, Åmdal
- Voll/Bolvik area line corrections: Bolvik–Rafnes rerouted to Rønningen, Knardalstrand–Rafnes rerouted to Knardalstrand–Rønningen
- Future grid only: Statnett's planned **Reskjem 420/132 kV station** added (bus + 400 MVA transformer + 132 kV line to TINNESGATA)

## Requirements

- Python 3.9+
- PyPSA, pandas, numpy, matplotlib, pydeck (for interactive maps)

```bash
mamba install pypsa pandas numpy matplotlib pydeck
```

## Author

Daniel James Whiting — Master's Thesis, University of South-Eastern Norway, 2026
