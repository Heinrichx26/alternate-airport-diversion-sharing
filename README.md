# Sharing mass flight diversions among alternate airports

Yanhong Lu, Huaiyu Zheng, Zhaoxin Chen, Yuxian Du and Tao Wen

Version [v3.0.0](https://github.com/Heinrichx26/alternate-airport-diversion-sharing/tree/v3.0.0) contains the [processed inputs](data/field/), [analysis and plotting code](src/field/), [routing policies](src/field/routing/) and [results](results/field/) for the comparison. The [v2.0.0 analysis](https://github.com/Heinrichx26/alternate-airport-diversion-sharing/tree/v2.0.0) is documented in [ORIGINAL.md](ORIGINAL.md). The code licence and data sources are described in [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

```text
git clone --branch v3.0.0 --depth 1 https://github.com/Heinrichx26/alternate-airport-diversion-sharing.git
cd alternate-airport-diversion-sharing
```

## Reproduction from saved results

Use Python 3.11 and an activated environment. From the repository root run `python -m pip install -r requirements.txt` once. `python src/field/challenge_exhibits.py` regenerates all nineteen numerical tables and six figures under `article/Comparative/Source/` without running the experiments. Each statistical figure has an editable SVG and a vector PDF with embedded text. The qualitative first table is part of the manuscript.

## Recompute from data

From the repository root run the commands in order. The first group checks the data, runs the original comparison, and regenerates the original 200 day-weighted fits. `--skip-refit` on `confirm.py` retains the archived original fits. `study.py development` optionally repeats the earlier in-sample exercise. Each full scenario has a small check first. The fitting and plotting stages are independent.

```text
python src/field/confirm.py
python src/field/exhibits.py --changes-only
python src/field/diagnostics.py --smoke
python src/field/diagnostics.py
python src/field/alternatives.py --smoke
python src/field/alternatives.py
python src/field/clock_check.py --smoke
python src/field/clock_check.py
python src/field/challenge.py smoke
python src/field/challenge.py tune
python src/field/challenge.py evaluate
python src/field/challenge.py refit-check
```

Change to `src/field` for the remaining module commands:

```text
python -m routing.sensitivity --smoke
python -m routing.sensitivity
python challenge.py refit
python -m routing.robustness --smoke
python -m routing.robustness
python -m routing.service_checks --smoke
python -m routing.service_checks
python -m routing.influence --smoke
python -m routing.influence
python -m routing.weight_checks --smoke
python -m routing.weight_checks
python -m routing.example --smoke
python -m routing.example
python challenge_exhibits.py
```

The 2024 flight history supplies decision fits. The 2025 outcomes supply separate scoring fits and the 2025 waves determine all selected policy settings. The extension follows inspection of the original January–September 2026 comparison and is exploratory. Estimates for changed plans are projections. `data/field/inputs.csv.gz` is the input before screening; `stations.csv` and `manifest.json` contain coordinates with time zones and monthly source checks. See `ORIGINAL.md` for data attribution. `SHA256SUMS.txt` lists checksums of the analysis files before regeneration.

## Routine traffic

The offline input `data/field/routine_traffic.csv` links each of 15,885 retained diversions to its preceding hour of routine traffic. The first three columns are event, airport and touchdown minute in Coordinated Universal Time. The last three give landings, arrivals at gates and total taxi-in minutes for those gate arrivals. `routing.service_checks` checks the row keys before computing mean taxi-in time and the empty-hour indicator. These measurements are used for observed associations. They do not enter the routing decisions.

To reconstruct this input from the original monthly files, work in a separate copy. Preserve the supplied `manifest.json` for comparison. From `src/field`, run `python fetch.py` for January, then `python fetch.py --full` for the remaining months. Compare the nine new checksums with the supplied manifest before continuing. The monthly files go to `data/field/monthly/2026_1.zip` through `2026_9.zip`. With the original files in place, run `python -m routing.traffic --smoke` and then `python -m routing.traffic`. The script checks each archive, converts local dates and times, verifies touchdown minutes and aggregates the 5,164,217 matching routine arrivals. The monthly archives are unnecessary for offline use.

## Policy implementations and adaptations

Each module under `src/field/routing` implements a decision rule used on common airport menus. The settings and clocks used for the transfer are in Supplementary Section S6. The original studies use different objectives and traffic models. The sources below identify the rule being implemented; the cited articles supply the bibliographic versions.

- `power.py`: [Varma, Castro and Maguluri](https://doi.org/10.1287/stsy.2024.0063), [author version](https://arxiv.org/abs/2208.07539), p. 7. Uniform sampling with replacement and uniform random ties among the shortest sampled entries. The sensitivity row `distinct` draws without replacement, up to the number of available airports.
- `speed.py`: [Bhambay, Büke and Mukhopadhyay](https://doi.org/10.1287/stsy.2023.0054), [author version](https://arxiv.org/abs/2312.10497), Definition 2.1, shortest queue with service-speed ties.
- `rank.py`: [Banerjee, Budhiraja and Estevez](https://doi.org/10.1287/moor.2023.0050), [author version](https://arxiv.org/abs/2302.10317), equation (1.1), finite mixture of shortest and uniform choices, lexicographic shortest ties.
- `sparse.py`: [Mendelson and Kuang](https://doi.org/10.1287/opre.2022.0359), [author version](https://arxiv.org/abs/2206.02410), deterministic mean service emulation with error-triggered updates, Sections 4 and 5.
- `greedy.py`: [Simchi-Levi, Zheng and Zhu](https://doi.org/10.1287/mnsc.2023.02588), basic greedy feasible matching in the constant-reward singleton case with reusable units. This transfer uses the model description in the published abstract. The other variants with decaying rewards and bundles are outside this comparison.
- `reusable.py`: [Goyal, Iyengar and Udwani](https://doi.org/10.1287/opre.2021.0695), [author version](https://arxiv.org/abs/2002.02430), Algorithms 1–2, fluid unit returns with thinned sampling and realised availability.
- `protection.py`: [Golrezaei, Jaillet and Zhou](https://doi.org/10.1287/opre.2023.0338), [author version](https://arxiv.org/abs/2306.12282), adaptive protection in Section 3 and ordered-demand ratios in equations (6)–(12). We optimise the discrete counterpart on integer demands and reserves, with station-hour budgets and fixed priorities. The smoke check verifies it against exhaustive enumeration on a small example.
- `reservations.py`: [Golrezaei and Yao](https://doi.org/10.1287/mnsc.2022.03335), [author version](https://arxiv.org/abs/2108.03517), Sections 4 and 5 and equation (13). Two reservation periods, next-period booking first, service of current commitments, early releases and mandatory carry-over. The flexible class can reserve a handling slot in the next clock hour if the aircraft is still en route at the boundary. Slots guide recommendations; landing times follow the common route rule.
- `insertion.py`: own predicted waiting risk plus changes for existing commitments. `tuning.py` chooses weights from the development grid. `evaluation.py` removes individual terms. `trees.py` and `sensitivity.py` add a distinct scoring model, three capacity comparisons and a common development ceiling. `refitting.py` and `robustness.py` use matched day weights for the extended uncertainty analysis.

## Output key

`results/field/routing/tune/` contains the 2025 grids, limits, settings and reserve curves. `results/field/routing/evaluation/` contains:

- `expanded.csv` and `expanded_events.csv.gz`: changes from recorded plans and raw sums per wave. `time` and `pairs` in changes are per flight; `high` and `moved` are percentage points. `log`, `bins`, `pulse`, `none` and `tree` are changes in predicted long waits per thousand from the hourly, grouped, burst, load-free and tree models. Simulation standard errors `mc_se` refer to the hourly contrast. Fallbacks and reports count the whole request stream.
- `expanded_contrasts.csv`: combined minus reference; date and destination blocks, 12,000 draws. The adjusted columns used for Figure 4 apply to the eleven displayed comparisons of the hourly outcome. `outcomes.csv`, `events.csv.gz` and `contrasts.csv` preserve the first set of scenarios. Table 8 reverses the signs of the unadjusted combined-minus-variant contrasts so positive values denote an increase upon removal. Table 10 uses the unadjusted timing comparisons.
- `budget.csv`: combined minus direct, both selected under the 25% development ceiling. `refits.csv`: repeat fits and choices conditional on settings; subtract within seed. `sparse_refits.csv`: paired differences for sparse reporting with station durations and simulated histories held fixed. `sparse_scenarios.csv` and `sparse_policies.csv`: tighter eligibility and forecast timing for sparse reporting. `tree.json`: recorded calibration of the tree model.
- `choices.csv`: two-station development cases in chronological order. Figure 1 uses the first choice changed by a single pending landing when the preferred alternative has zero close pairs. `choice_counts.json` counts changes at fixed preceding combined-rule choices across all flights with multiple options in large waves.
- `station.csv` and `duration_groups.csv`: contrasts in percentage points, with two-way clustered errors. `duration_rates.csv` reports observed counts and projected rates per 1,000 for fixed routes at 90, 120, 150 and 180 minutes. These are separate 2025 evaluation fits.
- `sequence_events.csv` and `sequence.csv`: wave totals and paired estimates by event date and destination. `reversals` counts later decisions that add a predecessor; `affected` counts the aircraft receiving at least one such predecessor. `other` is the initial risk at the end of the decision minute, `extra` is subsequent risk and `total` is their sum. The `count` column reports totals, `rate` and contrasts are per 1,000 flights. Table 6 reports raw counts in its first two numeric columns.
- `influence.csv`: policy minus reference per 1,000 remaining flights after omitting each wave, start date or intended destination from the totals. Assignments and station traffic histories are held fixed. `flights` gives the remaining denominator. Mean added risk in percentage points among affected flights is 100 times the sum of `extra` divided by the sum of `affected` in the corresponding wave totals.
- `monthly.csv` and `rescored.csv`: log-odds updates for April through September, using historical waves with a full reporting month omitted, and fixed assignments rescored for the same 5,623 flights. `matched_weights.csv` compares combined and direct risk at 80 common settings on each of two clocks, using the same waves throughout. Figure 6 gives ranges, quartiles and medians across costs, not confidence intervals.

`ORIGINAL.md` describes `results/field/test_run/`, `refit_run/`, `alternatives/`, `diagnostics/` and `clock/`. Reruns on different numerical libraries may vary in the last decimal. The two classes of uncertainty concern different questions: reweighting the evaluation waves at fixed fits, and refitting the decision and outcome models while holding policy settings fixed.
