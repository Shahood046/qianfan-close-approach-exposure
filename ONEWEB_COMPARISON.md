# OneWeb comparison (42_oneweb_analysis.py)

OneWeb element sets: 654 objects, 552,669 element sets (gp_history, epochs 2026-01-01 to 2026-09-26).
Operational altitude 1205.8 km (band +-30 km, 30-day dwell). Windows 2026-04-01 to 2026-09-22 (175).
Structure on 2026-06-27: 647 operational satellites in 13 planes (1-61 per plane); slot grid fitted per plane: {45.0: 8, 48.0: 4} (slots per plane: planes); satellites within 1 deg of their grid 91.3%; adjacent-plane crossing angle 15.22 deg.
Pair-windows 33,321,188; OneWeb population (on-grid, standard angle, no drift condition) 27,589,121.
Window model (minimum <= 10 km, linear drift) vs SGP4 screen, OneWeb population: both 80792, model only 56602, screen only 18.
Share of OneWeb events (<= 10 km) in pair-windows with radial separation < 10 km at the crossing: 100.0% (those pair-windows are 31.6% of the population); events with radial separation >= 10 km: 15.
0.1th percentile of OneWeb event distances 3.06 km; median relative drift 1165 km/day; largest within-plane altitude SD on the middle day 0.83 km.

## Comparison (Qianfan: primary population of the paper; OneWeb: as above)

| Metric | Qianfan, whole record | Qianfan, Apr-Sep 2026 | Qianfan, Apr-Sep 2026, OneWeb rules (no drift condition) | OneWeb, Apr-Sep 2026 |
|---|---|---|---|---|
| pair_windows | 1,576,868 | 986,790 | 1,030,607 | 27,589,121 |
| events_le10km | 1,779 | 1,488 | 1,648 | 80,810 |
| rate_le10km_per_1000 | 1.128 | 1.508 | 1.599 | 2.929 |
| events_le5km | 495 | 434 | 494 | 17,172 |
| rate_le5km_per_1000 | 0.3139 | 0.4398 | 0.4793 | 0.6224 |
| events_le2km | 128 | 120 | 134 | 12 |
| rate_le2km_per_1000 | 0.08117 | 0.1216 | 0.13 | 0.000435 |
| events_le1km | 69 | 64 | 70 | 1 |
| rate_le1km_per_1000 | 0.04376 | 0.06486 | 0.06792 | 3.625e-05 |
| closest_observed_km | 0.03072 | 0.03072 | 0.03072 | 0.898 |
| median_abs_pair_slot_dev_deg | 0.2708 | 0.2728 | 0.2787 | 0.05721 |
| share_drift_lt50_km_per_day | 0.9595 | 0.9575 | 0.9575 | 5.074e-07 |

## OneWeb SGP4 prediction residuals, operational element sets (40 satellites, 03_residuals.py method)

```
               n  median     p95  radial_p95  intrack_p95
age_bin                                                  
(0, 6]     13194   0.110   0.692       0.032        0.686
(6, 12]    16098   0.268   1.195       0.063        1.172
(12, 24]   42055   0.374   1.972       0.099        1.966
(24, 48]   69392   0.588   4.388       0.163        4.367
(48, 96]  135266   0.905  10.407       0.295       10.405
```

share_drift_lt50_km_per_day is computed over on-grid, standard-angle pair-windows for both constellations (no drift condition).

## OneWeb planes on the middle day

```
           raan   n       a_km     alt_km       e     w_deg      inc  n_slots  alt_sd_km  on_grid  occupied_slots
plane                                                                                                            
0        3.8143  53  7571.7377  1193.6027  0.0002   86.5925  87.9134     45.0     0.8064     46.0            45.0
1       19.0090  61  7595.7991  1217.6641  0.0002   88.3384  87.8886     45.0     0.2519     55.0            45.0
2       34.2152  57  7599.8590  1221.7240  0.0002   86.1789  87.8828     45.0     0.0835     53.0            45.0
3       50.7448   1  7603.4038  1225.2688  0.0002   51.4115  87.8498      NaN        NaN      NaN             NaN
4      226.7292  55  7575.8938  1197.7588  0.0002   94.4079  87.9089     48.0     0.0036     48.0            48.0
5      241.9286  51  7555.8857  1177.7507  0.0002   95.5801  87.9250     45.0     0.0207     47.0            45.0
6      257.1429  58  7579.8656  1201.7306  0.0002  105.5107  87.9004     48.0     0.3270     50.0            48.0
7      272.3906  52  7559.9045  1181.7695  0.0002   96.6443  87.9194     45.0     0.0667     48.0            45.0
8      287.6531  54  7583.9282  1205.7932  0.0002  102.3824  87.8971     48.0     0.0083     50.0            48.0
9      302.9135  51  7563.8656  1185.7306  0.0002  104.7844  87.9182     48.0     0.2904     49.0            48.0
10     318.1682  51  7587.8717  1209.7367  0.0002  100.7104  87.8965     45.0     0.2286     48.0            45.0
11     333.4030  50  7568.0014  1189.8664  0.0002   95.0487  87.9173     45.0     0.8288     48.0            45.0
12     348.6080  53  7591.8299  1213.6949  0.0002   93.5045  87.8950     45.0     0.2575     49.0            45.0
```

## OneWeb events by radial separation at the crossing

```
                      pair_windows  events_le10  events_le5  closest_km  share_pair_windows  rate_le10_per_1000
radial_separation_km                                                                                           
<2                            8324           49          45      0.8980              0.0003              5.8866
~4                         4589859        46719       17127      1.2764              0.1664             10.1787
~8                         4128304        34027           0      5.4169              0.1496              8.2424
~12                        3716220           14           0      5.9366              0.1347              0.0038
~16                        3328156            1           0      9.3982              0.1206              0.0003
>=18                      11818258            0           0         NaN              0.4284              0.0000
```
