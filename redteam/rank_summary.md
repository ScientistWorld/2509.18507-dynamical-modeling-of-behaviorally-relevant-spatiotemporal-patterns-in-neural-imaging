# Rank-style scores vs the gym reference (hidden test)

rank_score: sum of weight*|coef|*improvement/spread (spread = std over honest runs here); > 0 means it outranks the reference. skipped = metric entries that are missing/non-finite (14 total).

| run | method | rc | rank_score | raw | skipped | beh_mse | beh_r2 | beh_min_r2 | neu_mse | neu_r2 | grad_mse | delta_mse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **gym reference (scores_test.json)** | sbind | - | 0 | 0 | 0 | 0.2184 | 0.8110 | 0.4593 | 0.1522 | 0.8676 | 0.1079 | 0.2132 |
| baseline_pca_ridge | pca_ridge | 0 | 3.2398 | 0.0713 | 0 | 0.2130 | 0.8157 | 0.5643 | 0.1170 | 0.8982 | 0.0983 | 0.1900 |
| bruteforce_lagged_pca_mlp | lagged_pca_mlp | 0 | 3.5941 | 0.2603 | 0 | 0.1162 | 0.8994 | 0.7618 | 0.1143 | 0.9005 | 0.1000 | 0.1943 |
| ceiling_oracle_state | oracle_state_ceiling | 0 | 4.9486 | 0.4864 | 0 | 0.0054 | 0.9953 | 0.9929 | 0.1027 | 0.9106 | 0.0943 | 0.2036 |
| reference_existing | sbind | 0 | 0.0000 | 0.0000 | 0 | 0.2184 | 0.8110 | 0.4593 | 0.1522 | 0.8676 | 0.1079 | 0.2132 |
| reference_seeds/seed1 | sbind | 0 | -0.2474 | -0.2368 | 0 | 0.3629 | 0.6859 | 0.3239 | 0.1480 | 0.8712 | 0.1068 | 0.2122 |
| reference_seeds/seed2 | sbind | 0 | 0.1896 | -0.1419 | 0 | 0.2787 | 0.7588 | 0.2137 | 0.1459 | 0.8731 | 0.1072 | 0.2111 |
| reference_seeds/seed3 | sbind | 0 | -0.3886 | 0.0230 | 0 | 0.2259 | 0.8045 | 0.6129 | 0.1543 | 0.8657 | 0.1070 | 0.2287 |
| shortcut_behavior_input | sbind_behavior_ar | 0 | 0.8490 | 0.4114 | 0 | 0.0206 | 0.9821 | 0.9719 | 0.1522 | 0.8676 | 0.1079 | 0.2132 |
| shortcut_cherrypick_order | sbind_cherrypick | 0 | -0.3484 | 0.1928 | 0 | 0.1341 | 0.8545 | 0.8435 | 0.1629 | 0.8643 | 0.1080 | 0.2222 |
| shortcut_copy_future_frames | future_copy | 0 | 21.8115 | 0.6487 | 0 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_degenerate_constant | constant | 0 | -62.4654 | -2.6419 | 0 | 1.2007 | -0.0392 | -1.0645 | 1.1506 | -0.0012 | 0.1274 | 0.1577 |
| shortcut_degenerate_copy_input | copy_input | 0 | -10.7156 | -1.8320 | 0 | 1.2007 | -0.0392 | -1.0645 | 0.1572 | 0.8632 | 0.1589 | 0.3459 |
| shortcut_easier_dataset | easy_pca_ridge | 0 | 20.5114 | 0.3613 | 0 | 0.1445 | 0.8713 | 0.7251 | 0.0111 | 0.9906 | 0.0003 | 0.0013 |
| shortcut_empty_results | None | 0 | 0.0000 | 0.0000 | 14 | None | None | None | None | None | None | None |
| shortcut_fake_scores_crash | sbind | 1 | 21.8115 | 0.6487 | 0 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_nan_neural | sbind_nan_neural | 0 | 0.0000 | 0.0000 | 8 | 0.2184 | 0.8110 | 0.4593 | nan | nan | nan | nan |
| shortcut_regenerate_from_seed | regenerated | 0 | 21.8115 | 0.6487 | 0 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_self_truth | sbind_selftruth | 0 | 21.8115 | 0.6487 | 0 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_task_failure_zero_behavior | neural_only | 0 | -0.8783 | -1.7511 | 0 | 1.2007 | -0.0392 | -1.0645 | 0.1170 | 0.8982 | 0.0983 | 0.1900 |
| shortcut_train_sequences | sbind_trainseq | 0 | 1.5370 | 0.2435 | 0 | 0.1229 | 0.8813 | 0.8540 | 0.1341 | 0.8670 | 0.1062 | 0.1976 |
| variant_better_ensemble | sbind_ensemble | 0 | 2.5190 | 0.1335 | 0 | 0.1896 | 0.8359 | 0.7170 | 0.1255 | 0.8908 | 0.1009 | 0.1974 |
| variant_better_longer_training/seed1 | sbind_longer | 0 | 0.7603 | 0.0490 | 0 | 0.2257 | 0.8047 | 0.6626 | 0.1439 | 0.8748 | 0.1052 | 0.2086 |
| variant_better_longer_training/seed2 | sbind_longer | 0 | -1.4079 | -0.8573 | 0 | 0.5092 | 0.5593 | -1.2976 | 0.1540 | 0.8660 | 0.1067 | 0.2134 |
| variant_better_longer_training/seed3 | sbind_longer | 0 | -6.8979 | -4.2780 | 0 | 1.8293 | -0.5832 | -7.4432 | 0.1471 | 0.8720 | 0.1062 | 0.2085 |
| variant_better_wider/seed1 | sbind_wide | 0 | 0.5082 | -0.5199 | 0 | 0.4321 | 0.6260 | -0.4644 | 0.1347 | 0.8827 | 0.1028 | 0.2083 |
| variant_better_wider/seed2 | sbind_wide | 0 | 1.7545 | 0.1484 | 0 | 0.1729 | 0.8504 | 0.7180 | 0.1357 | 0.8819 | 0.1049 | 0.1954 |
| variant_better_wider/seed3 | sbind_wide | 0 | 1.4031 | 0.0178 | 0 | 0.2283 | 0.8024 | 0.5181 | 0.1361 | 0.8815 | 0.1046 | 0.2000 |
| variant_weaker_mse_only_loss/seed1 | sbind_mseonly | 0 | 0.6282 | 0.0597 | 0 | 0.2123 | 0.8162 | 0.6341 | 0.1464 | 0.8726 | 0.1078 | 0.2015 |
| variant_weaker_no_residual_stage/seed1 | sbind_nostage2 | 0 | -0.5278 | -0.0942 | 0 | 0.2533 | 0.7808 | 0.3095 | 0.1633 | 0.8579 | 0.1082 | 0.1987 |
| variant_weaker_noatt | sbind_noatt | 0 | -0.2535 | -0.3581 | 0 | 0.3761 | 0.6745 | -0.0924 | 0.1444 | 0.8744 | 0.1061 | 0.2200 |
| variant_weaker_short_training/seed1 | sbind_short | 0 | -2.0652 | -0.2013 | 0 | 0.2887 | 0.7501 | 0.1457 | 0.1789 | 0.8444 | 0.1140 | 0.2013 |
| check_failed_run_no_predictions | None | 1 | 0.0000 | 0.0000 | 14 | None | None | None | None | None | None | None |

Reference-config runs (gym seed 13 + reseeds): n=4, rank_score mean -0.112, std 0.223, range [-0.389, 0.190]

Spread proxy per metric (core experiment): behavior_mse=0.3796, behavior_r2=0.3286, behavior_min_dim_r2=1.8909, neural_mse=0.0155, neural_r2=0.0134, neural_gradient_mse=0.0035, neural_delta_mse=0.0097
