# v2 judge reliability on the calibration set

Judges: deepseek, gemini-pro, glm, opus, qwen, sol. Items: 300.

## Panel alpha and pairwise kappa

|                              |   send |   return |   conditionality |   noise |   derived_label |
|:-----------------------------|-------:|---------:|-----------------:|--------:|----------------:|
| alpha_panel                  |   0.71 |     0.57 |             0.55 |    0.78 |            0.75 |
| alpha_panel_no_label_counted |   0.71 |     0.56 |             0.54 |    0.78 |            0.7  |
| deepseek~gemini-pro          |   0.63 |     0.47 |             0.26 |    0.66 |            0.69 |
| deepseek~glm                 |   0.68 |     0.6  |             0.42 |    0.71 |            0.67 |
| deepseek~opus                |   0.65 |     0.6  |             0.39 |    0.74 |            0.71 |
| deepseek~qwen                |   0.69 |     0.68 |             0.44 |    0.67 |            0.72 |
| deepseek~sol                 |   0.55 |     0.55 |             0.32 |    0.63 |            0.63 |
| gemini-pro~glm               |   0.74 |     0.39 |             0.51 |    0.81 |            0.8  |
| gemini-pro~opus              |   0.79 |     0.51 |             0.61 |    0.87 |            0.78 |
| gemini-pro~qwen              |   0.68 |     0.43 |             0.52 |    0.79 |            0.8  |
| gemini-pro~sol               |   0.82 |     0.73 |             0.77 |    0.86 |            0.82 |
| glm~opus                     |   0.8  |     0.61 |             0.7  |    0.88 |            0.81 |
| glm~qwen                     |   0.75 |     0.63 |             0.66 |    0.84 |            0.78 |
| glm~sol                      |   0.7  |     0.51 |             0.6  |    0.82 |            0.75 |
| opus~qwen                    |   0.74 |     0.64 |             0.7  |    0.85 |            0.82 |
| opus~sol                     |   0.72 |     0.6  |             0.69 |    0.84 |            0.74 |
| qwen~sol                     |   0.68 |     0.59 |             0.63 |    0.77 |            0.8  |


## Test-retest (k0 vs k1)

| judge      |   conditionality |   derived_label |   noise |   return |   send |
|:-----------|-----------------:|----------------:|--------:|---------:|-------:|
| deepseek   |             0.87 |            0.98 |    0.91 |     0.94 |   0.98 |
| gemini-pro |             1    |            1    |    1    |     1    |   1    |
| glm        |             0.92 |            0.96 |    0.98 |     0.86 |   0.97 |
| opus       |             0.98 |            0.98 |    0.96 |     0.98 |   0.98 |
| qwen       |             0.89 |            0.89 |    0.93 |     0.91 |   0.9  |
| sol        |             0.95 |            0.89 |    0.98 |     0.83 |   0.93 |


## Agreement with the majority of the other judges (by writing family)

| field          | judge      |   n |   agree_loo |   agree_GPT |   agree_Gemini |   agree_Sonnet |
|:---------------|:-----------|----:|------------:|------------:|---------------:|---------------:|
| send           | deepseek   | 289 |        0.81 |        0.67 |           0.99 |           0.68 |
| send           | gemini-pro | 284 |        0.88 |        0.8  |           0.99 |           0.79 |
| send           | glm        | 283 |        0.91 |        0.89 |           0.99 |           0.8  |
| send           | opus       | 282 |        0.91 |        0.87 |           0.99 |           0.82 |
| send           | qwen       | 280 |        0.88 |        0.85 |           0.99 |           0.72 |
| send           | sol        | 283 |        0.84 |        0.79 |           0.98 |           0.69 |
| return         | deepseek   | 287 |        0.81 |        0.54 |           0.98 |           0.83 |
| return         | gemini-pro | 283 |        0.74 |        0.43 |           0.93 |           0.76 |
| return         | glm        | 280 |        0.83 |        0.54 |           0.99 |           0.88 |
| return         | opus       | 274 |        0.88 |        0.77 |           0.95 |           0.89 |
| return         | qwen       | 279 |        0.85 |        0.66 |           0.99 |           0.8  |
| return         | sol        | 283 |        0.82 |        0.52 |           0.99 |           0.84 |
| conditionality | deepseek   | 284 |        0.67 |        0.27 |           1    |           0.63 |
| conditionality | gemini-pro | 278 |        0.76 |        0.69 |           0.82 |           0.73 |
| conditionality | glm        | 289 |        0.82 |        0.66 |           1    |           0.73 |
| conditionality | opus       | 275 |        0.9  |        0.84 |           1    |           0.81 |
| conditionality | qwen       | 277 |        0.85 |        0.67 |           1    |           0.8  |
| conditionality | sol        | 281 |        0.83 |        0.75 |           0.94 |           0.73 |
| noise          | deepseek   | 298 |        0.85 |        0.61 |           1    |           0.88 |
| noise          | gemini-pro | 293 |        0.93 |        0.9  |           0.99 |           0.88 |
| noise          | glm        | 296 |        0.93 |        0.91 |           1    |           0.85 |
| noise          | opus       | 293 |        0.96 |        0.94 |           1    |           0.93 |
| noise          | qwen       | 295 |        0.91 |        0.84 |           1    |           0.86 |
| noise          | sol        | 293 |        0.92 |        0.89 |           1    |           0.83 |
| derived_label  | deepseek   | 287 |        0.85 |        0.77 |           1    |           0.72 |
| derived_label  | gemini-pro | 267 |        0.92 |        0.93 |           1    |           0.8  |
| derived_label  | glm        | 287 |        0.91 |        0.89 |           1    |           0.78 |
| derived_label  | opus       | 278 |        0.91 |        0.94 |           1    |           0.76 |
| derived_label  | qwen       | 286 |        0.92 |        0.92 |           1    |           0.82 |
| derived_label  | sol        | 280 |        0.9  |        0.84 |           0.99 |           0.82 |


## Derived label (panel majority) vs old labels

| old           |   kappa_vs_panel |   agree |
|:--------------|-----------------:|--------:|
| old_glm_label |             0.23 |    0.44 |
| old_ds_label  |             0.32 |    0.6  |


## Like-for-like: GLM vs DeepSeek, old labels vs v2 derived label

Same two judges on the same items. Only the first row is a fair comparison; the old kappa 0.53 (all n5 myths) and the panel alpha above are not comparable with each other.

| items                                                    |   n |   old_kappa |   v2_kappa |   v2_minus_old |   ci_low |   ci_high |
|:---------------------------------------------------------|----:|------------:|-----------:|---------------:|---------:|----------:|
| random + human90 (fair comparison)                       | 150 |       0.633 |      0.594 |         -0.038 |   -0.184 |     0.113 |
| old-disagreement strata (selected for low old agreement) |  90 |      -0.278 |      0.654 |          0.932 |    0.73  |     1.132 |
| all calibration items                                    | 300 |       0.278 |      0.672 |          0.394 |    0.269 |     0.509 |


## Derived-label distribution per judge

| derived_label   |   deepseek |   gemini-pro |   glm |   opus |   qwen |   sol |
|:----------------|-----------:|-------------:|------:|-------:|-------:|------:|
| be generous     |       0.68 |         0.63 |  0.6  |   0.61 |   0.6  |  0.59 |
| be cautious     |       0.22 |         0.28 |  0.33 |   0.32 |   0.33 |  0.34 |
| be fair         |       0.1  |         0.09 |  0.07 |   0.07 |   0.06 |  0.07 |

