# Monitoring checks (39_monitoring_checks.py)

Primary population: 1,576,868 pair-windows, 1,779 events (d_obs <= 10 km).

| Check | Value |
|---|---|
| Smallest 1% by nominal margin (15,769 pair-windows): share of events | 98.3% |
| Even-step share of pair-windows / of events | 41.1% / 98.0% |
| Random list of 15,769 even-step pair-windows: expected share of events | 2.4% |
| First half of the windows (before 2025-12-23): pair-windows / events | 364,981 / 206 |
| Second half: pair-windows / events | 1,211,887 / 1,573 |
| Cutoff fixed on the first half (its smallest 1%) | nominal margin <= 109.7 km |
| Share of first-half events below the cutoff | 98.5% |
| Share of second-half events below the same cutoff | 98.5% (those are 1.14% of second-half pair-windows) |
| ROC AUC of (-nominal margin), first half / second half | 0.997 / 0.997 |

Forecast: same pair h days earlier, flagged if its nominal margin <= 98.7 km (whole-record 1% cutoff).

| h (days) | Events with the pair present h days earlier | Recall | Share of pair-windows flagged | Events per 1,000 flagged / all |
|---|---|---|---|---|
| 1 | 1,682 | 99.2% | 1.00% | 109.7 / 1.10 |
| 7 | 1,545 | 98.8% | 0.99% | 106.7 / 1.07 |
| 14 | 1,369 | 97.5% | 0.97% | 101.0 / 1.01 |
| 30 | 1,079 | 92.4% | 0.93% | 91.3 / 0.92 |

Episode onsets (event, no event the day before): 339; consecutive flagged days before onset: median 5, quartiles 0 and 37; at least 1 day 68%, at least 7 days 47%.
