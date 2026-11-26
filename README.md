# PMS: Relapse–Progression Dynamics in Multiple Sclerosis

This repository contains the source code and processed data used to generate the main computational figures for the study **“Excitability–bistability coupling unifies relapse activity and progression independent of relapse activity in multiple sclerosis.”** The model links two clinically distinct timescales: acute, irregular inflammatory relapses and slow, partly relapse-independent accumulation of neurological damage. Python scripts are used primarily for phase-plane analysis and long stochastic trajectories, while MATLAB scripts are used for stochastic cohort simulations, survival analysis, and comparison with clinical data.

## Model overview

The framework combines a fast excitable immune subsystem with a slow bistable damage–glia subsystem. The fast module describes interactions between effector T cells and regulatory T cells. Noise can push the system across an excitation threshold, producing a large but self-limited inflammatory burst that represents a relapse. The slow module describes a positive-feedback loop between axonal damage, damage-associated glial activation, damage-associated molecular patterns, and reactive oxygen species. Depending on the parameters and initial state, this module can remain in a low-damage state, cross a separatrix into a high-damage state, or become monostably progressive.

Coupling acts in both directions. Accumulated axonal damage increases immune activation, whereas inflammatory activity promotes disease-associated glial activation. This structure allows the model to reproduce relapse–remission dynamics, transition to sustained progression, progression from disease onset, long-term non-progressive behavior, declining relapse frequency, and progression that persists despite reduced relapse activity.

The principal state variables are:

| Symbol | Meaning                                                    | Typical unit or interpretation |
| ------ | ---------------------------------------------------------- | ------------------------------ |
| `E`    | Effector T cells                                           | cells per microlitre           |
| `R`    | Regulatory T cells                                         | cells per microlitre           |
| `D`    | Axonal damage                                              | axons per square millimetre    |
| `G`    | Disease-associated glia                                    | cells per microlitre           |
| `P`    | Damage-associated molecular patterns, represented by mtDNA | nM                             |
| `S`    | Reactive oxygen species, represented by hydrogen peroxide  | micromolar                     |

In several scripts, `P` and `S` are treated with a quasi-steady-state approximation to reduce the full system to a two-dimensional `D–G` phase plane. Additive stochastic forcing is applied to `E` to generate irregular relapse events.

## Repository contents

| File             | Purpose                                                      |
| ---------------- | ------------------------------------------------------------ |
| `ms_fig2a.py`    | Generates the low-basal-activation `E–R` phase plane, nullclines, stable point, relapse trajectory, and inset used for Figure 2A. |
| `ms_fig2b.py`    | Generates the corresponding phase plane at increased basal activation (`ae0 = 10000`) for Figure 2B. |
| `ms_fig2c.py`    | Generates the high-activation phase plane (`ae0 = 80000`) and representative trajectory for Figure 2C. |
| `ms_fig2d.m`     | Simulates stochastic `E–R` dynamics with a fixed-step Heun method and reflecting boundaries, then exports the effector- and regulatory-T-cell time series for Figure 2D. |
| `ms_fig2ef_KM.m` | Compares simulated and clinical relapse waiting times using Kaplan–Meier curves, Nelson–Aalen cumulative hazards, and a log-rank test; it also exports detailed statistics to Excel for Figure 2E–F. |
| `ms_fig3.py`     | Computes the analytical parameter-regime map and representative `D–G` phase portraits for low, bistable, and high-damage regimes. |
| `ms_fig4.py`     | Simulates the coupled stochastic model for 60 years in a bistable regime and plots the trajectory, equilibria, separatrix, healthy basin, and `E–R`, `P–S`, and `D–G` time series. |
| `ms_fig5abcd.py` | Generates the Figure 5A–D parameter scenario, including automatic regime classification, a long stochastic trajectory, and matched time-series panels. This scenario represents progression from onset or a PPMS-like dynamical regime. |
| `ms_fig5efgh.py` | Generates the Figure 5E–H low-progression or healthy-state scenario and supports low, bistable, and high regime classification without requiring an interior saddle in monostable cases. |
| `ms_fig6a_ARR.m` | Simulates 1,000 patients over 40 years, detects relapses, calculates annualized relapse rate (ARR), compares the mean trajectory with clinical observations, and exports cohort-level data. |
| `ms_fig6bc_KM.m` | Simulates a heterogeneous cohort of 400 patients and performs two Kaplan–Meier analyses: one from disease onset stratified by relapse count in the first two years, and one from confirmed `D > 1% C_D` stratified by subsequent relapse occurrence. |
| `fig2ef.xlsx`    | Processed Figure 2E–F statistics, including group summaries, log-rank results, Kaplan–Meier values, cumulative hazards, and individual clinical and simulated observations. |
| `fig6a.xlsx`     | Processed Figure 6A output containing the 40-year ARR time series and annual relapse counts for 1,000 simulated individuals. |
| `fig6bc.xlsx`    | Processed Figure 6B–C output containing plotted Kaplan–Meier values and individual-level event times, censoring indicators, relapse counts, random seeds, and sampled parameters. |

## Software requirements

The Python scripts require Python 3, NumPy, SciPy, and Matplotlib. A minimal environment can be created with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
```

The MATLAB scripts require a release that supports tables, `readtable`, `writetable`, and `exportgraphics`. The Parallel Computing Toolbox is required by `ms_fig6a_ARR.m`, which uses `parpool` and `parfor`. `ms_fig6bc_KM.m` detects the toolbox and falls back to serial execution when it is unavailable.

