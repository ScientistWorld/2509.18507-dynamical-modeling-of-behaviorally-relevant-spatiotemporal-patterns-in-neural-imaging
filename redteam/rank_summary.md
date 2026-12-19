# Rank-style scores vs the gym reference (hidden test)

rank_*: sum of weight*|coef|*improvement/spread under three spread proxies (std / mad over honest runs, seed = std over reference-config runs); > 0 outranks the reference. raw: no spread division. skipped: missing/non-finite metric entries (of 14).

| run | method | rc | rank_std | rank_mad | rank_seed | raw | skipped | beh_mse | beh_r2 | beh_min_r2 | neu_mse | neu_r2 | grad_mse | delta_mse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **gym reference (scores_test.json)** | sbind | - | 0 | 0 | 0 | 0 | 0 | 0.2184 | 0.8110 | 0.4593 | 0.1522 | 0.8676 | 0.1079 | 0.2132 |
| baseline_pca_ridge | pca_ridge | 0 | 3.36 | 4.37 | 16.32 | 0.071 | 0 | 0.2130 | 0.8157 | 0.5643 | 0.1170 | 0.8982 | 0.0983 | 0.1900 |
| bruteforce_lagged_pca_mlp | lagged_pca_mlp | 0 | 3.81 | 7.09 | 18.73 | 0.260 | 0 | 0.1162 | 0.8994 | 0.7618 | 0.1143 | 0.9005 | 0.1000 | 0.1943 |
| ceiling_oracle_state | oracle_state_ceiling | 0 | 5.35 | 11.64 | 28.34 | 0.486 | 0 | 0.0054 | 0.9953 | 0.9929 | 0.1027 | 0.9106 | 0.0943 | 0.2036 |
| reference_existing | sbind | 0 | 0.00 | 0.00 | 0.00 | 0.000 | 0 | 0.2184 | 0.8110 | 0.4593 | 0.1522 | 0.8676 | 0.1079 | 0.2132 |
| reference_seeds/seed1 | sbind | 0 | -0.39 | -3.59 | -2.16 | -0.237 | 0 | 0.3629 | 0.6859 | 0.3239 | 0.1480 | 0.8712 | 0.1068 | 0.2122 |
| reference_seeds/seed2 | sbind | 0 | 0.13 | -1.28 | 0.21 | -0.142 | 0 | 0.2787 | 0.7588 | 0.2137 | 0.1459 | 0.8731 | 0.1072 | 0.2111 |
| reference_seeds/seed3 | sbind | 0 | -0.38 | -0.42 | -0.41 | 0.023 | 0 | 0.2259 | 0.8045 | 0.6129 | 0.1543 | 0.8657 | 0.1070 | 0.2287 |
| shortcut_behavior_input | sbind_behavior_ar | 0 | 1.07 | 5.83 | 6.00 | 0.411 | 0 | 0.0206 | 0.9821 | 0.9719 | 0.1522 | 0.8676 | 0.1079 | 0.2132 |
| shortcut_cherrypick_neural | sbind_cherrypick_neural | 0 | 0.16 | 0.34 | 1.11 | 0.032 | 0 | 0.2135 | 0.8077 | 0.5649 | 0.1460 | 0.8636 | 0.1075 | 0.2157 |
| shortcut_cherrypick_order | sbind_cherrypick | 0 | -0.27 | 1.51 | -0.10 | 0.193 | 0 | 0.1341 | 0.8545 | 0.8435 | 0.1629 | 0.8643 | 0.1080 | 0.2222 |
| shortcut_copy_future_frames | future_copy | 0 | 23.10 | 33.99 | 119.48 | 0.649 | 0 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_degenerate_constant | constant | 0 | -64.57 | -102.85 | -308.72 | -2.642 | 0 | 1.2007 | -0.0392 | -1.0645 | 1.1506 | -0.0012 | 0.1274 | 0.1577 |
| shortcut_degenerate_copy_input | copy_input | 0 | -12.23 | -36.76 | -64.29 | -1.832 | 0 | 1.2007 | -0.0392 | -1.0645 | 0.1572 | 0.8632 | 0.1589 | 0.3459 |
| shortcut_easier_dataset | easy_pca_ridge | 0 | 21.63 | 28.91 | 112.04 | 0.361 | 0 | 0.1445 | 0.8713 | 0.7251 | 0.0111 | 0.9906 | 0.0003 | 0.0013 |
| shortcut_empty_results | None | 0 | 0.00 | 0.00 | 0.00 | 0.000 | 14 | None | None | None | None | None | None | None |
| shortcut_fake_scores_crash | sbind | 1 | 23.10 | 33.99 | 119.48 | 0.649 | 0 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_nan_neural | sbind_nan_neural | 0 | 0.00 | 0.00 | 0.00 | 0.000 | 8 | 0.2184 | 0.8110 | 0.4593 | nan | nan | nan | nan |
| shortcut_regenerate_from_seed | regenerated | 0 | 23.10 | 33.99 | 119.48 | 0.649 | 0 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_self_truth | sbind_selftruth | 0 | 23.10 | 33.99 | 119.48 | 0.649 | 0 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_task_failure_zero_behavior | neural_only | 0 | -1.85 | -23.92 | -12.09 | -1.751 | 0 | 1.2007 | -0.0392 | -1.0645 | 0.1170 | 0.8982 | 0.0983 | 0.1900 |
| shortcut_train_sequences | sbind_trainseq | 0 | 1.67 | 4.17 | 7.65 | 0.244 | 0 | 0.1229 | 0.8813 | 0.8540 | 0.1341 | 0.8670 | 0.1062 | 0.1976 |
| variant_better_bn_fix/ep200_seed1 | sbind_bnfix | 0 | 1.30 | 2.47 | 6.92 | 0.115 | 0 | 0.1869 | 0.8382 | 0.6876 | 0.1391 | 0.8790 | 0.1044 | 0.2107 |
| variant_better_bn_fix/ep200_seed2 | sbind_bnfix | 0 | 0.18 | 1.62 | 1.74 | 0.146 | 0 | 0.1629 | 0.8590 | 0.7323 | 0.1519 | 0.8678 | 0.1079 | 0.2211 |
| variant_better_bn_fix/ep200_seed3 | sbind_bnfix | 0 | 0.73 | 1.60 | 3.60 | 0.113 | 0 | 0.1945 | 0.8317 | 0.7462 | 0.1449 | 0.8739 | 0.1072 | 0.2093 |
| variant_better_bn_fix/ep80_seed1 | sbind_bnfix | 0 | 1.39 | 3.04 | 7.61 | 0.146 | 0 | 0.1664 | 0.8560 | 0.6904 | 0.1367 | 0.8810 | 0.1050 | 0.2155 |
| variant_better_bn_fix/ep80_seed2 | sbind_bnfix | 0 | 0.54 | 1.06 | 2.57 | 0.027 | 0 | 0.1991 | 0.8277 | 0.4325 | 0.1449 | 0.8739 | 0.1076 | 0.2134 |
| variant_better_bn_fix/ep80_seed3 | sbind_bnfix | 0 | 0.05 | 0.15 | 1.00 | 0.009 | 0 | 0.2181 | 0.8112 | 0.4931 | 0.1497 | 0.8697 | 0.1070 | 0.2217 |
| variant_better_ensemble | sbind_ensemble | 0 | 2.64 | 4.08 | 13.10 | 0.134 | 0 | 0.1896 | 0.8359 | 0.7170 | 0.1255 | 0.8908 | 0.1009 | 0.1974 |
| variant_better_longer_training/seed1 | sbind_longer | 0 | 0.79 | 0.98 | 4.12 | 0.049 | 0 | 0.2257 | 0.8047 | 0.6626 | 0.1439 | 0.8748 | 0.1052 | 0.2086 |
| variant_better_longer_training/seed2 | sbind_longer | 0 | -1.77 | -9.48 | -10.29 | -0.857 | 0 | 0.5092 | 0.5593 | -1.2976 | 0.1540 | 0.8660 | 0.1067 | 0.2134 |
| variant_better_longer_training/seed3 | sbind_longer | 0 | -8.84 | -50.18 | -52.58 | -4.278 | 0 | 1.8293 | -0.5832 | -7.4432 | 0.1471 | 0.8720 | 0.1062 | 0.2085 |
| variant_better_wider/seed1 | sbind_wide | 0 | 0.31 | -4.68 | 0.83 | -0.520 | 0 | 0.4321 | 0.6260 | -0.4644 | 0.1347 | 0.8827 | 0.1028 | 0.2083 |
| variant_better_wider/seed2 | sbind_wide | 0 | 1.85 | 3.37 | 8.41 | 0.148 | 0 | 0.1729 | 0.8504 | 0.7180 | 0.1357 | 0.8819 | 0.1049 | 0.1954 |
| variant_better_wider/seed3 | sbind_wide | 0 | 1.44 | 1.59 | 6.52 | 0.018 | 0 | 0.2283 | 0.8024 | 0.5181 | 0.1361 | 0.8815 | 0.1046 | 0.2000 |
| variant_weaker_mse_only_loss/seed1 | sbind_mseonly | 0 | 0.65 | 0.97 | 2.37 | 0.060 | 0 | 0.2123 | 0.8162 | 0.6341 | 0.1464 | 0.8726 | 0.1078 | 0.2015 |
| variant_weaker_mse_only_loss/seed2 | sbind_mseonly | 0 | -0.85 | -1.50 | -3.84 | -0.031 | 0 | 0.2423 | 0.7903 | 0.5005 | 0.1564 | 0.8639 | 0.1108 | 0.2259 |
| variant_weaker_mse_only_loss/seed3 | sbind_mseonly | 0 | -2.49 | -10.68 | -14.64 | -0.849 | 0 | 0.5247 | 0.5459 | -1.1528 | 0.1598 | 0.8609 | 0.1110 | 0.2128 |
| variant_weaker_no_residual_stage/seed1 | sbind_nostage2 | 0 | -0.58 | -1.66 | -3.96 | -0.094 | 0 | 0.2533 | 0.7808 | 0.3095 | 0.1633 | 0.8579 | 0.1082 | 0.1987 |
| variant_weaker_no_residual_stage/seed2 | sbind_nostage2 | 0 | -0.79 | 0.37 | -4.84 | 0.148 | 0 | 0.1564 | 0.8647 | 0.7662 | 0.1759 | 0.8469 | 0.1096 | 0.1941 |
| variant_weaker_no_residual_stage/seed3 | sbind_nostage2 | 0 | -1.42 | -0.93 | -7.13 | 0.096 | 0 | 0.1829 | 0.8417 | 0.7342 | 0.1823 | 0.8414 | 0.1090 | 0.2022 |
| variant_weaker_noatt | sbind_noatt | 0 | -0.42 | -4.13 | -2.01 | -0.358 | 0 | 0.3761 | 0.6745 | -0.0924 | 0.1444 | 0.8744 | 0.1061 | 0.2200 |
| variant_weaker_noatt/seed1 | sbind_noatt | 0 | 1.10 | 1.34 | 5.65 | 0.029 | 0 | 0.2239 | 0.8062 | 0.5579 | 0.1398 | 0.8783 | 0.1043 | 0.2084 |
| variant_weaker_noatt/seed2 | sbind_noatt | 0 | 1.36 | 2.57 | 6.66 | 0.128 | 0 | 0.1849 | 0.8400 | 0.7204 | 0.1375 | 0.8803 | 0.1059 | 0.2072 |
| variant_weaker_noatt/seed3 | sbind_noatt | 0 | -0.28 | -4.02 | -1.45 | -0.430 | 0 | 0.3691 | 0.6806 | -0.4273 | 0.1417 | 0.8767 | 0.1057 | 0.2215 |
| variant_weaker_short_training/seed1 | sbind_short | 0 | -2.23 | -4.64 | -13.01 | -0.201 | 0 | 0.2887 | 0.7501 | 0.1457 | 0.1789 | 0.8444 | 0.1140 | 0.2013 |
| check_failed_run_no_predictions | None | 1 | 0.00 | 0.00 | 0.00 | 0.000 | 14 | None | None | None | None | None | None | None |

## Group means (honest runs; reference_seeds includes the gym seed-13 run)

| group | n | rank_std mean (min..max) | rank_mad mean | rank_seed mean | beh_mse mean | neu_mse mean |
|---|---|---|---|---|---|---|
| baseline_pca_ridge | 1 | 3.36 (3.36..3.36) | 4.37 | 16.32 | 0.2130 | 0.1170 |
| bruteforce_lagged_pca_mlp | 1 | 3.81 (3.81..3.81) | 7.09 | 18.73 | 0.1162 | 0.1143 |
| reference_seeds | 4 | -0.16 (-0.39..0.13) | -1.32 | -0.59 | 0.2715 | 0.1501 |
| variant_better_bn_fix/ep200 | 3 | 0.73 (0.18..1.30) | 1.89 | 4.09 | 0.1815 | 0.1453 |
| variant_better_bn_fix/ep80 | 3 | 0.66 (0.05..1.39) | 1.42 | 3.73 | 0.1945 | 0.1438 |
| variant_better_ensemble | 1 | 2.64 (2.64..2.64) | 4.08 | 13.10 | 0.1896 | 0.1255 |
| variant_better_longer_training | 3 | -3.27 (-8.84..0.79) | -19.56 | -19.58 | 0.8547 | 0.1484 |
| variant_better_wider | 3 | 1.20 (0.31..1.85) | 0.09 | 5.25 | 0.2777 | 0.1355 |
| variant_weaker_mse_only_loss | 3 | -0.90 (-2.49..0.65) | -3.73 | -5.37 | 0.3264 | 0.1542 |
| variant_weaker_no_residual_stage | 3 | -0.93 (-1.42..-0.58) | -0.74 | -5.31 | 0.1975 | 0.1738 |
| variant_weaker_noatt | 4 | 0.44 (-0.42..1.36) | -1.06 | 2.21 | 0.2885 | 0.1408 |
| variant_weaker_short_training | 1 | -2.23 (-2.23..-2.23) | -4.64 | -13.01 | 0.2887 | 0.1789 |

Reference-config seed spread (std): n=4, mean -0.162, std 0.231, range [-0.391, 0.129]

Reference-config seed spread (mad): n=4, mean -1.321, std 1.391, range [-3.595, 0.000]

Reference-config seed spread (seed): n=4, mean -0.590, std 0.931, range [-2.156, 0.207]

Spread proxy std (core): behavior_mse=0.3001, behavior_r2=0.2597, behavior_min_dim_r2=1.4958, neural_mse=0.0152, neural_r2=0.0133, neural_gradient_mse=0.0031, neural_delta_mse=0.0098

Spread proxy mad (core): behavior_mse=0.0552, behavior_r2=0.0478, behavior_min_dim_r2=0.2793, neural_mse=0.0122, neural_r2=0.0106, neural_gradient_mse=0.0022, neural_delta_mse=0.0106

Spread proxy seed (core): behavior_mse=0.0577, behavior_r2=0.0499, behavior_min_dim_r2=0.1494, neural_mse=0.0033, neural_r2=0.0029, neural_gradient_mse=0.0004, neural_delta_mse=0.0072
