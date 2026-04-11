# Telemark Power Grid — PyPSA Model

A PyPSA-based power system model of the Telemark region in Norway, investigating nuclear energy integration pathways for increasing baseload demand.

## Overview

This project models the transmission (420/300 kV) and regional (132/66 kV) power grid in Telemark county using [PyPSA](https://pypsa.org/). The model runs hourly optimal power flow (8,784 hours) across four scenarios to evaluate how nuclear energy could support growing electricity demand in the Grenland area.

[View interactive map (download and open in browser)](telemark_interactive_detail.html)

![Telemark power grid network topology](scripts/telemark_grid_map.png)

### Key results

| Scenario | Demand (GWh) | Hydro (GWh) | Nuclear (GWh) | Net Import (GWh) | Import share |
|----------|-------------|-------------|---------------|-------------------|-------------|
| Base case | 5,479 | 14,278 | 0 | -8,818 (export) | 6.4% |
| Increased demand | 17,820 | 14,278 | 0 | +3,523 | 20.9% |
| Co-located SMRs | 17,820 | 14,278 | 4,507 | -983 (export) | 9.0% |
| Large nuclear | 17,820 | 14,278 | 7,511 | -3,988 (export) | 7.8% |

## Model components

- **85 buses** across 4 voltage levels (420, 300, 132, 66 kV)
- **108 overhead lines and cables** totalling ~2,000 km
- **11 transformer links** connecting voltage levels
- **120 hydro generators** (2,677 MW) with hourly availability profiles
- **2 solar generators** (20 MW) with hourly irradiance profiles
- **13 external grid connections** for power exchange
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
│   └── GUI_ENERGY_PRICES_*.csv            # Hourly NO2 day-ahead spot prices (ENTSO-E)
├── scripts/
│   ├── TelemarkNetworkTopology.py          # Phase 1: Build network topology
│   ├── TelemarkLoadAssignment.py           # Phase 2: Assign loads + availability profiles
│   ├── TelemarkScenarios.py               # Phase 3: Define demand/generation scenarios
│   ├── TelemarkAnalysis.py                # Phase 4: Run OPF + produce results
│   ├── TelemarkResultsPlotting.py         # Dispatch, import/export, and line loading plots
│   └── TelemarkBusPiePlot.py              # Network map with generation/demand pie charts
├── telemark_pypsa_export/                  # Exported network topology
├── telemark_loaded_network/                # Network with loads + profiles
├── telemark_interactive_overview.html      # Interactive map (overview zoom)
├── telemark_interactive_detail.html        # Interactive map (detail zoom)
├── scenarios/                              # Scenario network variants
│   ├── 1_base/
│   ├── 2_increased_demand/
│   ├── 3_colocated_smr/
│   └── 4_large_nuclear/
└── results/                                # Analysis outputs
    ├── plots/                              # Dispatch, line loading, import/export plots
    └── tables/                             # Scenario comparison CSV
```

## Workflow

Run scripts in sequence — each builds on the previous output:

1. **TelemarkNetworkTopology.py** — Parses NVE shapefiles/CSVs, builds PyPSA network, creates geographic plots
2. **TelemarkLoadAssignment.py** — Adds 2024 hourly municipal loads, applies hydro/solar availability profiles, assigns hourly NO2 spot prices to external grid, exports interactive HTML maps
3. **TelemarkScenarios.py** — Creates four scenario variants with scaled demand and nuclear generation (with 90% CF availability profile and planned outage)
4. **TelemarkAnalysis.py** — Runs linear OPF (8,784 hours per scenario), produces comparison tables and CSVs
5. **TelemarkResultsPlotting.py** — Generates dispatch, line loading, and import/export plots from results CSVs
6. **TelemarkBusPiePlot.py** — Generates network map overlays with generation/demand pie charts per bus

## Data sources

- **Grid infrastructure**: [NVE Nedlastingsløsning](https://nedlasting.nve.no/) — transformer stations, overhead lines
- **Power plants**: NVE — hydro and solar plant registry
- **Boundaries**: Kartverket — kommune borders (N250)
- **Consumption**: Hourly municipal data per group (households, industry, business)
- **Availability profiles**: Hourly hydro profile from Elhub and hourly solar profile from PVGIS
- **Marginal costs**: Technology cost assumptions from Frew et al. (2025), [SSRN 6467238](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6467238)
- **Electricity spot prices**: Hourly NO2 day-ahead prices for 2024 from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)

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

## Requirements

- Python 3.9+
- PyPSA, pandas, numpy, matplotlib, pydeck (for interactive maps)

```bash
mamba install pypsa pandas numpy matplotlib pydeck
```

## Author

Daniel James Whiting — Master's Thesis, University of South-Eastern Norway, 2026
