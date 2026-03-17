# Telemark Power Grid — PyPSA Model

A PyPSA-based power system model of the Telemark region in Norway, built for Master's thesis research.

## Overview

This project models the transmission (420/300 kV) and regional (132/66 kV) power grid in Telemark county using [PyPSA](https://pypsa.org/). The model includes:

- **112 buses** across 5 voltage levels (420, 300, 145, 132, 66 kV)
- **100 overhead lines** totalling 2,016 km
- **15 transformers** connecting voltage levels at multi-voltage stations
- **128 operational hydro power plants** (2,712 MW)
- **2 approved solar power plants** (20 MW)
- **33 external grid connections** for power exchange with neighboring regions
- **185 hourly load profiles** based on real 2024 consumption data (5,479 GWh annual)

## Project structure

```
Telemark_Model/
├── .gitignore
├── README.md
├── data/                                    # Raw data from NVE, Kartverket and Elhub
│   ├── Transformatorstasjoner.csv
│   ├── Transmisjonsnett luftledning.csv/.shp
│   ├── Regionalnett luftledning.csv/.shp
│   ├── Vannkraftverk.csv/.shp
│   ├── Solkraft_konsesjonsbehandling.csv/.shp
│   ├── Kommunegrense_N250.csv/.shp
│   ├── consumption_norway.csv              # Hourly consumption (not tracked in git)
│   └── ...
├── scripts/
│   ├── TelemarkNetworkTopology.py          # Phase 1: Build network topology
│   ├── TelemarkLoadAssignment.py           # Phase 2: Assign loads from consumption data
│   ├── TelemarkScenarios.py               # Phase 3: Define future scenarios
│   └── TelemarkAnalysis.py                # Phase 4: Run power flow and analysis
├── telemark_pypsa_export/                  # Exported network topology (no loads)
└── telemark_loaded_network/                # Exported network with base case loads
```

## Workflow

The scripts are designed to run in sequence, each building on the previous output:

1. **TelemarkNetworkTopology.py** — Builds the network from raw NVE data. Parses shapefiles and CSVs, creates buses from transformer stations, matches line endpoints to stations, adds generators, creates geographic plots. Exports to `telemark_pypsa_export/`.

2. **TelemarkLoadAssignment.py** — Imports the network, loads hourly consumption data for all 17 Telemark kommuner (2024), distributes loads across buses with industrial load overrides for Porsgrunn (Herøya) and Bamble (RØNNINGEN/Brevik). Exports to `telemark_loaded_network/`.

3. **TelemarkScenarios.py** — (In development) Defines future scenarios: scaled industry demand, datacenter load in Skien, nuclear generation.

4. **TelemarkAnalysis.py** — (In development) Runs hourly power flow across all 8,784 hours, compares scenarios, identifies bottlenecks.

## Data sources

- **Grid data**: [NVE Nedlastingsløsning](https://nedlasting.nve.no/) — transformer stations, overhead lines
- **Power plants**: NVE — hydro and solar plant registry
- **Boundaries**: Kartverket — kommune and fylke borders (N250/N1000)
- **Consumption**: Hourly municipal consumption data per group (households, industry, business)

All geographic data uses **EUREF89 UTM Zone 33N** (EPSG:25833). The plotting code includes a built-in converter to WGS84 lat/lon.

## Key model characteristics

| Component | Count | Detail |
|-----------|-------|--------|
| Buses | 112 | Across 5 voltage levels |
| Lines | 100 | 2,016 km total |
| Transformers | 15 | At multi-voltage stations |
| Hydro generators | 128 | 2,712 MW total capacity |
| Solar generators | 2 | 20 MW (approved projects) |
| External grid connections | 33 | Import/export at border |
| Loads | 185 | Hourly profiles, 8,784 hours |
| Annual demand | 5,479 GWh | Peak: 977 MW, Mean: 624 MW |

## Load distribution

- **Industry in Porsgrunn** → Herøy_132 (Herøya industrial area)
- **Industry in Bamble** → Split 50/50 between RØNNINGEN and Brevik
- **Households and business** → Distributed evenly across buses in each kommune
- Manual underground cable connections added for Opdalen-Sørtveit and Herøya-Knardalstrand

## Requirements

- Python 3.9+
- PyPSA
- pandas
- numpy
- matplotlib

Install via Mamba/Conda:
```bash
mamba install pypsa pandas numpy matplotlib
```

## Current status

- [x] Network topology (buses, lines, transformers, generators)
- [x] Line segment merging (191 segments → 141 lines)
- [x] External grid connections at 33 boundary buses
- [x] Manual underground cable connections (Opdalen, Herøya)
- [x] Geographic visualization (full map + Grenland zoom)
- [x] Base case load assignment (2024 hourly data, 17 kommuner)
- [ ] Future demand scenarios (scaled industry, datacenter)
- [ ] Nuclear generation scenarios
- [ ] Hourly power flow analysis (8,784 hours)
- [ ] Bottleneck and congestion analysis

## Author

Daniel Jamea Whiting — Master's Thesis, University of South-Eastern Norway, 2026