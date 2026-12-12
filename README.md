# Sharing mass flight diversions among alternate airports

**Arrival commitments and the risk of prolonged tarmac waits**  
Yanhong Lu, Zhaoxin Chen, Yuxian Du and Tao Wen

[Release v2.0.0](https://github.com/Heinrichx26/alternate-airport-diversion-sharing/releases/tag/v2.0.0) contains the code, public data extracts and results for the 2024–2026 analysis. Download `Research_Materials.zip` for the standalone reproduction package. In the repository, use `src/field/`, `data/field/` and `results/field/`. The earlier 2024–2025 analysis and its instructions remain available in [v1.0.0](https://github.com/Heinrichx26/alternate-airport-diversion-sharing/tree/v1.0.0).

The 2024 records inform airport selection, the 2025 records inform the outcome models, and January through September 2026 provides the temporal evaluation. Of 15,885 retained diversions in 2026, 6,943 belonged to 313 waves with at least ten flights. Recorded waits are observed outcomes. The policy comparisons use hypothetical revisions to recorded airport and landing-time proposals.

## Quick start

Use Python 3.11 in an activated virtual environment. Run these commands from the repository root or the directory containing the extracted `README.md`:

```bash
python -m pip install -r requirements.txt
python src/field/exhibits.py
```

The analysis works offline after installation. The second command regenerates three figures as PDF and SVG files and ten numerical tables as LaTeX files under `article/Strengthened/Source/`. It reads saved results only. To inspect the primary comparison directly, open `results/field/test_run/changes.csv` and `results/field/test_run/contrasts.csv`. Run calculations in a working copy to retain the original output files for comparison.

## Reproduction

1. `python src/field/exhibits.py` generates all three vector statistical figures and the tables directly from saved results, including the archived 200 refits. It does not run the replay.
2. `python src/field/confirm.py --skip-refit` verifies month coverage, checks sequential choices and prediction consistency on a development prefix, runs the small comparison with two refits and reproduces the main temporal evaluation, 50 repetitions of each sampling rule and 4,000 resamples per grouping. Run `python src/field/confirm.py` without that option to repeat the 200 day-weighted fits and assignments as well. The full version can take several minutes.
3. `python src/field/diagnostics.py --smoke` then `python src/field/diagnostics.py` checks order changes, subsequent arrivals, intercept calibration and timing perturbations. `python src/field/alternatives.py --smoke` then `python src/field/alternatives.py` evaluates ten-minute batches, stricter options and upper tails. `python src/field/clock_check.py --smoke` then `python src/field/clock_check.py` reconstructs the exploratory clock from departure information. It generates `results/field/clock` with paired contrasts and counts of late recommendations. Re-run `python src/field/exhibits.py` to update the exhibits.
4. To reproduce the exploratory 2025 calculations, run `python src/field/study.py development` after step 2. The 2025 outcome estimates use the same year; the main evaluation uses the later period. Timing errors, the departure-based clock, directional checks, the half-year intercept adjustment, joint batches, strict eligibility and tail means are supplementary analyses.

## Files and units

- `data/field/inputs.csv.gz`: service date, carrier, flight number, origin, planned destination, departure clock, alternate landing count, first alternate, wheels-on and wheels-off clocks, total and longest tarmac minutes. Local clocks follow the reporting data's hour-minute convention. `stations.csv` gives airport identifiers, coordinates in degrees and time zones. The input extract precedes the analytic screens in Table 2.
- Sources: https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ and https://ourairports.com/data/ . The 2026 archive locations, raw row and day counts and SHA-256 checksums are in `data/field/manifest.json`. `fetch.py` documents the 2026 extraction. The offline starting point is the supplied consolidated extract. The optional `--stage` switch is for reconstruction from upstream data and requires monthly extracts, the earlier diversion source, full airport list and timezonefinder outside this archive. Leave this switch off for the analysis here.
- `results/field/test_run`: `policies.csv` holds sums for each rule and setting, `changes.csv` differences versus the recorded plan per flight (waits per 1,000 and high load in percentage points), `events.csv` separate large-wave sums and `contrasts.csv` paired intervals. Probability, change and high-load differences in the contrasts file are scaled per 1,000; time and weighted pairs are per flight. The prediction tables describe recorded flights only. `gradient.csv` uses proportions for the waiting outcome and logarithms for tarmac duration.
- `results/field/refit_run/refits.csv`: seed and rule, with paired differences from the recorded sequence for each draw. `diagnostics` and `alternatives` contain the additional analyses. Paired errors in the timing check are shared across rules. `SHA256SUMS.txt` describes the original files before re-execution.

## Attribution

Flight data come from the US Bureau of Transportation Statistics, Reporting Carrier On-Time Performance. Airport locations come from OurAirports. Time zone identifiers were assigned from coordinates using `timezonefinder` 6.5.9, based on [Timezone Boundary Builder](https://github.com/evansiroky/timezone-boundary-builder) and [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). The [repository licence](https://github.com/Heinrichx26/alternate-airport-diversion-sharing/blob/v2.0.0/LICENSE) applies to the code. Third-party data retain their respective terms.
