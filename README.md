# Telemark Power Grid — PyPSA Model

A PyPSA-based power system model of the Telemark region in Norway, built for Master's thesis research.

## Overview

This project models the transmission (420/300 kV) and regional (132/66 kV) power grid in Telemark county using [PyPSA](https://pypsa.org/). The model includes:

- **64 transformer stations** from NVE data
- **191 overhead line segments** (27 transmission + 164 regional)
- **128 operational hydro power plants** (2,712 MW total capacity)
- **2 approved solar power plants** (20 MW)
- **17 Telemark kommune boundaries** for spatial analysis

## Project structure

```
Telemark_Model/
├── .gitignore
├── README.md
├── data/                                # Raw data from NVE and Kartverket
│   ├── Transformatorstasjoner.csv
│   ├── Transmisjonsnett luftledning.csv
│   ├── Transmisjonsnett luftledning.shp
│   ├── Regionalnett luftledning.csv
│   ├── Regionalnett luftledning.shp
│   ├── Vannkraftverk.csv
│   ├── Vannkraftverk.shp
│   ├── Solkraft_konsesjonsbehandling.csv
│   ├── Solkraft_konsesjonsbehandling.shp
│   ├── Kommunegrense_N250.csv
│   ├── Kommunegrense_N250.shp
│   └── ...
└── scripts/
    └── TelemarkNetworkTopology.py       # Main network builder + plotting
```

## Data sources

- **Grid data**: [NVE Nedlastingsløsning](https://nedlasting.nve.no/) — transformer stations, overhead lines
- **Power plants**: NVE — hydro and solar plant registry
- **Boundaries**: Kartverket — kommune and fylke borders (N250/N1000)

All data uses the **EUREF89 UTM Zone 33N** (EPSG:25833) coordinate system.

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

## Usage

1. Place all data files in the `data/` folder
2. Run the topology builder:
   ```bash
   python scripts/TelemarkNetworkTopology.py
   ```
3. The script will:
   - Load all data (stations, lines, plants, kommune boundaries)
   - Build the PyPSA network topology
   - Print a detailed inspection report
   - Generate geographic plots of the network
   - Export the network to CSV

## Current status

- [x] Network topology (buses, lines, transformer links, generators)
- [x] Geographic visualization
- [ ] Merge multi-segment lines (75 skipped segments)
- [ ] Clean up isolated buses
- [ ] External grid connections for power exchange
- [ ] Load assignment from municipal consumption data
- [ ] Network aggregation
- [ ] Scenario analysis (nuclear, expanded solar)
- [ ] Power flow / OPF

## Coordinate system

The raw data is in UTM Zone 33N. The plotting code includes a built-in converter to WGS84 lat/lon for geographic visualization.

## License

[Add your license here]

## Author

[Your Name] — Master's Thesis, [Your University], 2026
