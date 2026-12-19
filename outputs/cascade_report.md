| Set | Prior | Auto-accepted P / R / F1 | Recall incl. review | Auto-finalized (exact) | Model calls / chart | Codes that skipped the Navigator |
|---|---|---|---|---|---|---|
| dev (11) | off | 1.00 / 0.92 / 0.96 | 1.00 | 9/11 (9) | 7.5 | 0 |
| dev (11) | knn | 1.00 / 0.92 / 0.96 | 1.00 | 9/11 (9) | 7.5 | 0 |
| dev (11) | sim_good | 1.00 / 0.96 / 0.98 | 1.00 | 10/11 (10) | 5.3 | 15 |
| dev (11) | sim_noisy | 0.96 / 0.88 / 0.92 | 0.96 | 9/11 (8) | 5.8 | 10 |
| holdout (7) | off | 0.70 / 0.47 / 0.56 | 0.67 | 2/7 (1) | 7.1 | 0 |
| holdout (7) | knn | 0.70 / 0.47 / 0.56 | 0.67 | 2/7 (1) | 7.1 | 0 |
| holdout (7) | sim_good | 0.83 / 0.67 / 0.74 | 0.73 | 2/7 (1) | 5.4 | 9 |
| holdout (7) | sim_noisy | 0.75 / 0.60 / 0.67 | 0.67 | 2/7 (1) | 5.7 | 7 |

Thresholds: accept_prob=0.9, min_evidence=0.6, top_k=5. Model calls counted offline as LLM-equivalent calls.
