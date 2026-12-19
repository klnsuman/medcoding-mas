| Set | Prior | Auto-accepted P / R / F1 | Recall incl. review | Auto-finalized (exact) | Model calls / chart | Codes that skipped the Navigator |
|---|---|---|---|---|---|---|
| dev (14) | off | 1.00 / 0.87 / 0.93 | 0.97 | 10/14 (10) | 8.0 | 0 |
| dev (14) | knn | 1.00 / 0.87 / 0.93 | 0.97 | 10/14 (10) | 8.0 | 0 |
| dev (14) | sim_good | 1.00 / 0.94 / 0.97 | 0.97 | 12/14 (12) | 5.9 | 17 |
| dev (14) | sim_noisy | 0.93 / 0.87 / 0.90 | 0.90 | 12/14 (10) | 5.9 | 17 |
| holdout (9) | off | 0.67 / 0.44 / 0.53 | 0.61 | 2/9 (1) | 7.2 | 0 |
| holdout (9) | knn | 0.67 / 0.44 / 0.53 | 0.61 | 2/9 (1) | 7.2 | 0 |
| holdout (9) | sim_good | 0.88 / 0.78 / 0.82 | 0.78 | 4/9 (3) | 5.1 | 13 |
| holdout (9) | sim_noisy | 0.79 / 0.61 / 0.69 | 0.67 | 2/9 (1) | 5.7 | 9 |

Thresholds: accept_prob=0.9, min_evidence=0.6, top_k=5. Model calls counted offline as LLM-equivalent calls.
