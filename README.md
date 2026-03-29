# Telemark Power Grid — PyPSA Model

A PyPSA-based power system model of the Telemark region in Norway, investigating nuclear energy integration pathways for increasing baseload demand.

## Overview

This project models the transmission (420/300 kV) and regional (132/66 kV) power grid in Telemark county using [PyPSA](https://pypsa.org/). The model runs hourly optimal power flow (8,784 hours) across four scenarios to evaluate how nuclear energy could support growing electricity demand in the Grenland industrial area.

![Telemark power grid network topology](scripts/telemark_grid_map.png)

### Key results

| Scenario | Demand (GWh) | Hydro (GWh) | Nuclear (GWh) | Net Import (GWh) | Import share | Load shedding |
|----------|-------------|-------------|---------------|-------------------|-------------|---------------|
| Base case | 5,479 | 14,952 | 0 | -9,494 (export) | 0% | 0 |
| Increased demand | 17,820 | 14,952 | 0 | +2,839 | 17.1% | 8.4 GWh |
| Co-located SMRs | 17,820 | 14,952 | 5,270 | -2,423 (export) | 2.2% | 0 |
| Large nuclear | 17,820 | 14,952 | 8,784 | -5,945 (export) | 0.1% | 8.4 GWh |

## Model components

- **86 buses** across 5 voltage levels (420, 300, 145, 132, 66 kV)
- **95 overhead lines** totalling 1,862 km
- **15 transformer links** connecting voltage levels
- **120 hydro generators** (2,677 MW) with hourly availability profiles
- **2 solar generators** (20 MW) with hourly irradiance profiles
- **24 external grid connections** for power exchange
- **143 hourly load profiles** from real 2024 municipal consumption data (5,479 GWh)

## Scenarios

1. **Base case** — Current 2024 demand with existing hydro + solar generation
2. **Increased demand** — Porsgrunn industry ×4.12, Bamble industry ×2.16, Google datacenter 672 MW at Rød
3. **Co-located SMRs** — Increased demand + 300 MW SMR at Herøya + 300 MW SMR at Rød
4. **Large nuclear** — Increased demand + 1000 MW conventional nuclear at Grenland (420 kV)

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
│   └── TelemarkAnalysis.py                # Phase 4: Run OPF + produce results
├── telemark_pypsa_export/                  # Exported network topology
├── telemark_loaded_network/                # Network with loads + profiles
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
2. **TelemarkLoadAssignment.py** — Adds 2024 hourly municipal loads, applies hydro/solar availability profiles, assigns hourly NO2 spot prices to external grid
3. **TelemarkScenarios.py** — Creates four scenario variants with scaled demand and nuclear generation
4. **TelemarkAnalysis.py** — Runs linear OPF (8,784 hours per scenario), produces comparison tables and plots

## Data sources

- **Grid infrastructure**: [NVE Nedlastingsløsning](https://nedlasting.nve.no/) — transformer stations, overhead lines
- **Power plants**: NVE — hydro and solar plant registry
- **Boundaries**: Kartverket — kommune borders (N250)
- **Consumption**: Hourly municipal data per group (households, industry, business)
- **Availability profiles**: Hourly hydro profile from Elhub and hourly solar profile from PVGIS
- **Marginal costs**: Technology cost assumptions from Frew et al. (2025), [SSRN 6467238](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6467238)
- **Electricity spot prices**: Hourly NO2 day-ahead prices for 2024 from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)

## Load distribution

- **Industry in Porsgrunn** → Herøy_132 (Herøya industrial area)
- **Industry in Bamble** → Split 50/50 between RØNNINGEN and Brevik
- **Households and business** → Distributed evenly across buses in each kommune
- Manual underground cable connections: Opdalen-Sørtveit, Herøya-Knardalstrand, Brevik-Brevik_24kV, Brevik-Langesund

## Requirements

- Python 3.9+
- PyPSA, pandas, numpy, matplotlib

```bash
mamba install pypsa pandas numpy matplotlib
```

## Author

Daniel James Whiting — Master's Thesis, University of South-Eastern Norway, 2026
