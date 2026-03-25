# -*- coding: utf-8 -*-
"""
Telemark Power Grid - Results Plotting
======================================
Create report-ready plots from exported hourly CSV results.

Input:  results/hourly_*.csv
Output: results/plots/

Author: Daniel James Whiting
Date: 2026
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path.home() / "Documents" / "MasterThesis" / "Telemark_Model"
RESULTS_DIR = BASE_DIR / "results"

SCENARIO_NAMES = {
    '1_base': 'Base case',
    '2_increased_demand': 'Increased demand',
    '3_colocated_smr': 'Co-located SMRs',
    '4_large_nuclear': 'Large nuclear',
}

SCENARIO_COLORS = {
    '1_base': '#1565C0',
    '2_increased_demand': '#E65100',
    '3_colocated_smr': '#2E7D32',
    '4_large_nuclear': '#7B1FA2',
}

SCENARIO_LABELS = {
    '1_base': 'Base case',
    '2_increased_demand': 'Increased demand',
    '3_colocated_smr': 'Co-located SMRs',
    '4_large_nuclear': 'Large nuclear',
}

def load_hourly_results():
    """Load exported hourly CSVs into a dict of DataFrames."""
    results = {}

    for scenario_name in SCENARIO_NAMES:
        filepath = RESULTS_DIR / f"hourly_{scenario_name}.csv"
        if filepath.exists():
            df = pd.read_csv(filepath, parse_dates=['timestamp'])
            results[scenario_name] = df
            print(f"Loaded {filepath.name}: {len(df)} rows")
        else:
            print(f"WARNING: Missing {filepath.name}")

    return results


# --------------------------------------------------------------------------
# PLOTTING
# --------------------------------------------------------------------------

def plot_dispatch_comparison(results_dict, output_dir):
    """Stacked bar chart of annual generation mix per scenario."""
    fig, ax = plt.subplots(figsize=(10, 6))

    scenarios = list(results_dict.keys())
    labels = [SCENARIO_LABELS.get(s, s) for s in scenarios]
    x = np.arange(len(scenarios))
    width = 0.6

    hydro = [results_dict[s]['hydro_mw'].sum() / 1000 for s in scenarios]
    nuclear = [results_dict[s]['nuclear_mw'].sum() / 1000 for s in scenarios]
    solar = [results_dict[s]['solar_mw'].sum() / 1000 for s in scenarios]
    imp = [results_dict[s]['import_mw'].sum() / 1000 for s in scenarios]
    shed = [results_dict[s]['load_shedding_mw'].sum() / 1000 for s in scenarios]

    bars_hydro = ax.bar(x, hydro, width, label='Hydro', color='#1565C0')
    bars_nuclear = ax.bar(x, nuclear, width, bottom=hydro, label='Nuclear', color='#7B1FA2')
    bottom2 = [h + n for h, n in zip(hydro, nuclear)]
    bars_solar = ax.bar(x, solar, width, bottom=bottom2, label='Solar', color='#FFC107')
    bottom3 = [b + s for b, s in zip(bottom2, solar)]
    bars_import = ax.bar(x, imp, width, bottom=bottom3, label='Import', color='#E65100')
    bottom4 = [b + i for b, i in zip(bottom3, imp)]
    if max(shed) > 0:
        ax.bar(x, shed, width, bottom=bottom4, label='Load shedding', color='#D32F2F')

    # Demand line
    demand = [results_dict[s]['total_demand_mw'].sum() / 1000 for s in scenarios]
    ax.plot(x, demand, 'ko--', markersize=8, linewidth=2, label='Demand', zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Annual energy (GWh)', fontsize=11)
    ax.set_title('Annual generation mix by scenario', fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'dispatch_comparison.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: dispatch_comparison.png")
    plt.show()


def plot_import_export_bars(results_dict, output_dir):
    """Simple import/export bar chart per scenario."""
    fig, ax = plt.subplots(figsize=(10, 5))

    scenarios = list(results_dict.keys())
    labels = [SCENARIO_LABELS.get(s, s) for s in scenarios]
    x = np.arange(len(scenarios))
    width = 0.35

    imp = [results_dict[s]['import_mw'].sum() / 1000 for s in scenarios]
    exp = [results_dict[s]['export_mw'].sum() / 1000 for s in scenarios]

    ax.bar(x - width/2, imp, width, label='Import', color='#E65100', alpha=0.85)
    ax.bar(x + width/2, exp, width, label='Export', color='#1565C0', alpha=0.85)

    # Add value labels
    for i in range(len(scenarios)):
        if imp[i] > 0:
            ax.text(i - width/2, imp[i] + 100, f'{imp[i]:.0f}',
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
        if exp[i] > 0:
            ax.text(i + width/2, exp[i] + 100, f'{exp[i]:.0f}',
                    ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Annual energy (GWh)', fontsize=11)
    ax.set_title('Grid import and export by scenario', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'import_export_comparison.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: import_export_comparison.png")
    plt.show()


def plot_net_import_duration(results_dict, output_dir):
    """Duration curve of net import (sorted hourly values) for all scenarios."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for scenario_name, df in results_dict.items():
        net_import = df['import_mw'] - df['export_mw']
        sorted_vals = net_import.sort_values(ascending=False).values
        hours = np.arange(1, len(sorted_vals) + 1)
        color = SCENARIO_COLORS.get(scenario_name, '#333333')
        label = SCENARIO_LABELS.get(scenario_name, scenario_name)
        ax.plot(hours, sorted_vals, color=color, linewidth=1.5,
                label=label, alpha=0.85)

    ax.axhline(y=0, color='black', linewidth=0.5, linestyle='-')
    ax.fill_between([0, 8784], 0, ax.get_ylim()[1], alpha=0.05, color='red')
    ax.fill_between([0, 8784], ax.get_ylim()[0], 0, alpha=0.05, color='blue')

    ax.set_xlabel('Hours (sorted)', fontsize=11)
    ax.set_ylabel('Net import (MW)\n(positive = import, negative = export)', fontsize=10)
    ax.set_title('Net import duration curve', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 8784)
    ax.legend(fontsize=9, loc='upper right', framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'net_import_duration.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: net_import_duration.png")
    plt.show()


def plot_monthly_energy_balance(results_dict, output_dir):
    """Monthly stacked energy balance for each scenario (2x2 grid)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()

    for idx, (scenario_name, df) in enumerate(results_dict.items()):
        ax = axes[idx]
        df_monthly = df.copy()
        df_monthly['month'] = pd.to_datetime(df_monthly['timestamp']).dt.month

        monthly = df_monthly.groupby('month').agg({
            'hydro_mw': 'sum',
            'nuclear_mw': 'sum',
            'solar_mw': 'sum',
            'import_mw': 'sum',
            'export_mw': 'sum',
            'total_demand_mw': 'sum',
            'load_shedding_mw': 'sum',
        }) / 1000  # Convert to GWh

        months = monthly.index
        month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

        # Stacked generation
        ax.bar(months, monthly['hydro_mw'], color='#1565C0', label='Hydro', width=0.7)
        ax.bar(months, monthly['nuclear_mw'], bottom=monthly['hydro_mw'],
               color='#7B1FA2', label='Nuclear', width=0.7)
        bottom2 = monthly['hydro_mw'] + monthly['nuclear_mw']
        ax.bar(months, monthly['solar_mw'], bottom=bottom2,
               color='#FFC107', label='Solar', width=0.7)
        bottom3 = bottom2 + monthly['solar_mw']
        ax.bar(months, monthly['import_mw'], bottom=bottom3,
               color='#E65100', label='Import', width=0.7)

        # Export as negative
        ax.bar(months, -monthly['export_mw'], color='#90CAF9',
               label='Export', width=0.7, alpha=0.7)

        # Demand line
        ax.plot(months, monthly['total_demand_mw'], 'ko-', markersize=4,
                linewidth=1.5, label='Demand', zorder=5)

        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_labels, fontsize=7)
        ax.set_title(SCENARIO_LABELS.get(scenario_name, scenario_name),
                     fontsize=10, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if idx == 0:
            ax.legend(fontsize=7, loc='upper left', ncol=2, framealpha=0.9)

    axes[0].set_ylabel('Monthly energy (GWh)', fontsize=10)
    axes[2].set_ylabel('Monthly energy (GWh)', fontsize=10)

    fig.suptitle('Monthly energy balance by scenario',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'monthly_energy_balance.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: monthly_energy_balance.png")
    plt.show()


def plot_grenland_balance(results_dict, output_dir):
    """Weekly average Grenland area power balance — area chart."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()

    for idx, (scenario_name, df) in enumerate(results_dict.items()):
        ax = axes[idx]
        df_weekly = df.copy()
        df_weekly['timestamp'] = pd.to_datetime(df_weekly['timestamp'])
        df_weekly = df_weekly.set_index('timestamp')

        # Resample to weekly averages
        weekly = df_weekly[['grenland_demand_mw', 'grenland_local_gen_mw']].resample('W').mean()

        ax.fill_between(weekly.index, 0, weekly['grenland_local_gen_mw'],
                        alpha=0.5, color='#1565C0', label='Local generation')
        ax.plot(weekly.index, weekly['grenland_demand_mw'],
                color='#D32F2F', linewidth=1.5, label='Demand')

        # Shade deficit area
        deficit = (weekly['grenland_demand_mw'] - weekly['grenland_local_gen_mw']).clip(lower=0)
        ax.fill_between(weekly.index,
                        weekly['grenland_local_gen_mw'],
                        weekly['grenland_demand_mw'],
                        where=weekly['grenland_demand_mw'] > weekly['grenland_local_gen_mw'],
                        alpha=0.3, color='#E65100', label='Deficit (needs grid)')

        ax.set_title(SCENARIO_LABELS.get(scenario_name, scenario_name),
                     fontsize=10, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if idx == 0:
            ax.legend(fontsize=8, loc='upper left', framealpha=0.9)

    axes[0].set_ylabel('Power (MW)', fontsize=10)
    axes[2].set_ylabel('Power (MW)', fontsize=10)

    fig.suptitle('Grenland area power balance (weekly average)',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'grenland_balance.png'),
                dpi=200, bbox_inches='tight', facecolor='white')
    print("  Saved: grenland_balance.png")
    plt.show()


def main():
    print("=" * 60)
    print("TELEMARK POWER GRID - RESULTS PLOTTING")
    print("=" * 60)

    os.makedirs(RESULTS_DIR / "plots", exist_ok=True)

    hourly_results = load_hourly_results()

    if not hourly_results:
        print("No hourly result CSVs found.")
        return

    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)

    plot_dispatch_comparison(hourly_results, RESULTS_DIR)
    plot_import_export_bars(hourly_results, RESULTS_DIR)
    plot_net_import_duration(hourly_results, RESULTS_DIR)
    plot_monthly_energy_balance(hourly_results, RESULTS_DIR)
    plot_grenland_balance(hourly_results, RESULTS_DIR)

    print("\n" + "=" * 60)
    print("PLOTTING COMPLETE")
    print("=" * 60)
    print(f"\nPlots saved to: {RESULTS_DIR / 'plots'}")


if __name__ == "__main__":
    main()


# print("\n" + "=" * 60)
# print("GENERATING PLOTS")
# print("=" * 60)

# plot_dispatch_comparison(hourly_results, RESULTS_DIR)
# plot_import_export_bars(hourly_results, RESULTS_DIR)
# plot_net_import_duration(hourly_results, RESULTS_DIR)
# plot_monthly_energy_balance(hourly_results, RESULTS_DIR)
# plot_grenland_balance(hourly_results, RESULTS_DIR)


