# Review checks (43_review_checks.py)

## 1. Intervals under dependence (95%, percentile)

Point values: share of events in the smallest 1% 98.3%; even/odd rate ratio 71; attributable share 63.3%.

| Resampling | Smallest-1% share | Even/odd rate ratio | Attributable share |
|---|---|---|---|
| 7-day blocks | 97.1%-99.2% | 41-158 | 53.8%-71.4% |
| 30-day blocks | 97.2%-99.4% | 47-131 | 52.3%-76.5% |
| 60-day blocks | 97.5%-99.6% | 44-146 | 49.8%-88.2% |
| launch-pair clusters (63) | 76.4%-99.0% | 17-217 | 48.3%-89.1% |

(Smallest-1% share from 300 replicates, the others from 1,000.)

## 2. Screening inside the region the model can reach (nominal margin < 260 cos(gamma/2) km)

Pair-windows in reach: 13,673 (0.9%); events in reach: 1,752 of 1,779.
ROC AUC of (-nominal margin): all 0.997; in reach 0.702.
Even-step pair-windows in reach: AUC 0.694.
Precision of the smallest-1% list (events per flagged pair-window): 11.1%.

## 3. Qianfan vs OneWeb, 2026-04-01 to 2026-09-22

Satellite-days (operational satellites summed over windows): Qianfan 20,981, OneWeb 112,681.

| Population | Pair-windows | Events <=10 / 5 / 2 / 1 km | Passes <=10 / 5 / 2 km |
|---|---|---|---|
| Qianfan primary | 986,790 | 1,488 / 434 / 120 / 64 | 21,707 / 5,964 / 1,538 |
| Qianfan OneWeb rules | 1,030,607 | 1,648 / 494 / 134 / 70 | 22,118 / 6,109 / 1,563 |
| Qianfan standard angle only | 1,159,800 | 2,046 / 621 / 163 / 80 | 23,394 / 6,449 / 1,644 |
| OneWeb on-grid | 27,589,121 | 80,810 / 17,172 / 12 / 1 | 88,790 / 17,487 / 12 |
| OneWeb standard angle only | 33,311,574 | 97,312 / 20,755 / 40 / 4 | 107,816 / 21,206 / 41 |

Ratio Qianfan / OneWeb (30-day moving-block bootstrap 95% interval, same day blocks for both):

| Comparison | Measure | <=10 km | <=5 km | <=2 km |
|---|---|---|---|---|
| Qianfan primary vs OneWeb on-grid | events per pair-window | 0.515 (0.449-0.629) | 0.707 (0.498-0.917) | 280 (107-341) |
| Qianfan primary vs OneWeb on-grid | events per satellite-day | 0.0989 (0.0673-0.133) | 0.136 (0.076-0.188) | 53.7 (17.2-68.2) |
| Qianfan primary vs OneWeb on-grid | passes per satellite-day | 1.31 (0.736-1.83) | 1.83 (0.82-2.62) | 688 (161-883) |
| Qianfan OneWeb rules vs OneWeb on-grid | events per pair-window | 0.546 (0.488-0.663) | 0.77 (0.566-0.968) | 299 (138-379) |
| Qianfan OneWeb rules vs OneWeb on-grid | events per satellite-day | 0.11 (0.077-0.146) | 0.155 (0.0903-0.215) | 60 (22.5-80.6) |
| Qianfan OneWeb rules vs OneWeb on-grid | passes per satellite-day | 1.34 (0.764-1.86) | 1.88 (0.82-2.65) | 700 (171-924) |
| Qianfan standard angle only vs OneWeb standard angle only | events per pair-window | 0.604 (0.559-0.723) | 0.859 (0.699-1.04) | 117 (70.3-151) |
| Qianfan standard angle only vs OneWeb standard angle only | events per satellite-day | 0.113 (0.0786-0.152) | 0.161 (0.103-0.223) | 21.9 (9.67-29.4) |
| Qianfan standard angle only vs OneWeb standard angle only | passes per satellite-day | 1.17 (0.653-1.63) | 1.63 (0.751-2.33) | 215 (60.5-284) |

Per-pair-window rates cross at a threshold of 4.40 km (OneWeb higher above it).
Rates per pair-window at 3 / 4 km, Qianfan vs OneWeb: 0.219 vs 0.0027 and 0.317 vs 0.138 per 1,000.

