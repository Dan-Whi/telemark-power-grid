# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PyPSA-based linear optimal power flow (OPF) model of the Telemark power grid in Norway. The research investigates transmission constraints under four nuclear energy scenarios for increasing industrial demand in the Grenland area. Master's thesis project (University of South-Eastern Norway, 2026).

## Running the Model

Scripts must be executed in sequence — each phase depends on the previous phase's outputs:

```bash
python scripts/TelemarkNetworkTopology.py   # → telemark_pypsa_export/
python scripts/TelemarkLoadAssignment.py    # → telemark_loaded_network/
python scripts/TelemarkScenarios.py         # → scenarios/{1_base,2_increased_demand,3_colocated_smr,4_large_nuclear}/
python scripts/TelemarkAnalysis.py          # → results/ (CSVs + tables)
python scripts/TelemarkResultsPlotting.py   # → results/plots/
python scripts/TelemarkBusPiePlot.py        # → results/plots/ (network maps)
```

Run individual scripts directly (`python scripts/<script>.py`) — each has a `if __name__ == "__main__"` block. No test suite exists.

## Dependencies

No `requirements.txt`. Install with:

```bash
mamba install pypsa pandas numpy matplotlib highs
```

Key versions: PyPSA 0.20+, HiGHS solver (must be installed separately for OPF).

## Architecture

**Four-phase pipeline, all procedural (no classes):**

1. **TelemarkNetworkTopology.py** — Parses NVE shapefiles/CSVs to build a PyPSA network: 86 buses (5 voltage levels: 66–420 kV), 95 lines, 15 transformer links, 120 hydro + 2 solar + 24 external grid generators. Outputs static network CSVs.

2. **TelemarkLoadAssignment.py** — Maps 2024 hourly municipal consumption (17 Telemark municipalities, 5,479 GWh) to buses. Applies hourly hydro/solar availability profiles. Sets ENTSO-E NO2 spot prices as marginal costs for external grid generators.

3. **TelemarkScenarios.py** — Branches the base network into 4 scenarios by scaling industrial demand and adding nuclear generators. Key parameters are hardcoded at the top of the file (e.g. `PORSGRUNN_INDUSTRY_MULTIPLIER = 4.12`, `DATACENTER_MW = 672`, `SMR_CAPACITY_MW = 300`, `LARGE_NUCLEAR_MW = 1000`).

4. **TelemarkAnalysis.py** — Runs linear OPF (HiGHS) for all 4 scenarios over 8,784 hourly snapshots. Outputs per-generator dispatch, per-line flows, hourly summaries, and congestion statistics. Load shedding generators (1e4 €/MWh) are added as a feasibility check — they should dispatch zero in all valid scenarios.

**TelemarkResultsPlotting.py** and **TelemarkBusPiePlot.py** read from `results/` CSVs only — they do not reload PyPSA network objects.

## Key Hardcoded Parameters

All scenario constants, bus lists, and electrical parameters live at the top of each script (lines ~37–84). The most important:

- `GRENLAND_BUSES` (TelemarkAnalysis.py) — 15 buses defining the industrial study area
- `LINE_PARAMS` (TelemarkNetworkTopology.py) — resistance/reactance per km by voltage level
- Nuclear marginal cost: **€9/MWh** (literature value)
- Temporal resolution: **8,784 hours** (full year 2024, hourly)
- Coordinate system: **EUREF89 UTM Zone 33** (EPSG:25833)

## Data Notes

- `data/consumption_norway.csv` (2.7 GB) is **not in git** — must be obtained separately from NVE/Elhub
- Hydro/solar availability profiles and ENTSO-E spot prices for 2024 are included in `data/`
- Results CSVs (generators-p, lines-p0) are ~19 MB each — tracked in git but large
