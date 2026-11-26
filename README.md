# Sharing a mass flight diversion among alternate airports

Analysis code, processed public inputs and numerical results for the article
**Sharing mass flight diversions among alternate airports: Congestion-induced tarmac-delay risk and load-dependent acceptance**
(Yanhong Lu, Yuxian Du, Zhaoxin Chen, Tao Wen).

The code measures how the number of diverted arrivals at an alternate airport changes tarmac time and
the probability of long tarmac delays, checks the allocation propositions numerically, and compares
allocation rules for diverted flights with the exact optimum of each diversion event.

## Setup

Use Python 3.11 or later, from the repository root:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

`requirements.txt` records the versions used to check this release. The exact optima use the
open-source HiGHS solver through `highspy`.

## Data

| Input | Source | Location |
|---|---|---|
| Monthly on-time performance records, January 2024 to December 2025 | Bureau of Transportation Statistics, Reporting Carrier On-Time Performance (1987-present), https://www.transtats.bts.gov/ | `data/processed/` (extracted tables) |
| Airport coordinates | OurAirports, https://ourairports.com/data/ | `data/raw/airports/airports.csv` |

The monthly BTS files are about 0.6 GB in total and are not stored here. `src/extract_bts.py`
rebuilds the three extracted tables from downloaded monthly ZIP or CSV files:

```bash
python src/extract_bts.py --sources "path/to/On_Time_Reporting_*.zip"
```

## Smoke checks

Run these before any full calculation:

```bash
python src/theory_check.py
python src/allocation.py --max-events 4 --out smoke_alloc
python src/benchmark.py --max-events 2 --time-limit 5 --out smoke_bench
```

## Calculation map

| Result in the article | Program | Output |
|---|---|---|
| Diversion events, UTC times, alternate loads | `src/prepare.py` | `data/processed/diversions_prepared.csv.gz` |
| Load response of tarmac time and tarmac-delay risk (Tables 3-4, Fig. 2a-b) | `src/congestion.py` | `results/congestion/` |
| Identification checks and 2024-to-2025 out-of-sample test (Table 5, Fig. 2c) | `src/robustness.py` | `results/robustness/` |
| Descriptive statistics and concentration thresholds (Table 2, Fig. 3) | `src/describe.py` | `results/describe/` |
| Numerical check of the propositions (Supplementary Section S2) | `src/theory_check.py` | `results/theory/` |
| Allocation rules and sensitivity settings (Tables 6 and 9, Fig. 4) | `src/run_allocation_suite.py`, then `src/summarize_allocation.py` | `results/alloc_*/`, `results/allocation_summary.csv` |
| Method families and exact optima (Tables 7-8, Supplementary Table S1) | `src/benchmark.py`, then `src/summarize_benchmark.py` | `results/benchmark/`, `results/benchmark_*.csv`, `results/benchmark_stats.json` |
| Event-level reliability (Table 8) | `src/reliability_metrics.py` (reads saved event tables) | `results/reliability_metrics.csv` |

`src/benchmark.py` writes one record per event under `results/benchmark/chunks/` and resumes from
existing records. Each exact solve is limited to 120 s by default.

## Figures and tables

The plotting scripts read only the saved results and do not rerun the experiments:

```bash
cd src/plots
python fig_dose.py
python fig_threshold.py
python fig_frontier.py
python make_tables.py
```

Figures are written to `figures/` and LaTeX tables to `tables/`.

## Licence

The code is released under the MIT License. Third-party data are described in `THIRD_PARTY_NOTICES.md`.