# Frozen-myth ablation: does the moral of the myth read predict the next send or return?

Built by `analyses/moral_judge_v2/frozen_myth_moral_play.py`. Every interval is a 95% interval from redrawing whole runs (2000 draws). Send in dollars (0-5); return as a share of the tripled amount (0-1).

## Judges agree (glm vs qwen, 324 of 328 founding myths answered by both)

Gemini myths almost always say 'give everything', so every judge agrees on them; the second column leaves them out.

|                |   all myths |   GPT and Sonnet myths only |
|:---------------|------------:|----------------------------:|
| send           |        0.74 |                        0.72 |
| return         |        0.6  |                        0.58 |
| conditionality |        0.62 |                        0.59 |
| label          |        0.73 |                        0.71 |


## Judges agree (glm vs deepseek, 328 of 328 founding myths answered by both)

Gemini myths almost always say 'give everything', so every judge agrees on them; the second column leaves them out.

|                |   all myths |   GPT and Sonnet myths only |
|:---------------|------------:|----------------------------:|
| send           |        0.65 |                        0.62 |
| return         |        0.59 |                        0.58 |
| conditionality |        0.46 |                        0.42 |
| label          |        0.66 |                        0.64 |


## Judges agree (qwen vs deepseek, 324 of 328 founding myths answered by both)

Gemini myths almost always say 'give everything', so every judge agrees on them; the second column leaves them out.

|                |   all myths |   GPT and Sonnet myths only |
|:---------------|------------:|----------------------------:|
| send           |        0.65 |                        0.62 |
| return         |        0.57 |                        0.56 |
| conditionality |        0.64 |                        0.61 |
| label          |        0.65 |                        0.63 |



# Judge: glm

## Founding-myth labels by family

| family   |   be cautious |   be fair |   be generous |   no label |   All |
|:---------|--------------:|----------:|--------------:|-----------:|------:|
| GPT      |           103 |        19 |            86 |         26 |   234 |
| Gemini   |             0 |         0 |            22 |          0 |    22 |
| Sonnet   |            19 |         9 |            44 |          0 |    72 |
| All      |           122 |        28 |           152 |         26 |   328 |


## 1. Generous minus cautious, per condition

`raw_gap`: mean after a generous myth minus mean after a cautious one, all decisions. In dyads every agent reads one myth all game, so this compares agents in different runs. `same_player_gap` (populations only): the same comparison inside each player, averaged over players who read both.

| condition                                 | outcome      |   n_runs |   n_after_generous |   n_after_cautious |   raw_gap |   raw_lo |   raw_hi |   same_player_gap |   sp_lo |   sp_hi |
|:------------------------------------------|:-------------|---------:|-------------------:|-------------------:|----------:|---------:|---------:|------------------:|--------:|--------:|
| dyad | 1 GPT + 1 Gemini | game_myth       | sent         |        6 |                 28 |                 16 |     -0.46 |    -0.94 |    -0.13 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | game_myth       | return_share |        6 |                 28 |                 16 |     -0.06 |    -0.13 |     0.01 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | myth_game       | sent         |        6 |                 41 |                 13 |      0.19 |    -0.15 |     1.02 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | myth_game       | return_share |        6 |                 39 |                 14 |     -0.01 |    -0.06 |     0.06 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | game_myth       | sent         |        6 |                 28 |                 20 |     -0.31 |    -0.92 |     0.32 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | game_myth       | return_share |        6 |                 28 |                 20 |      0    |    -0.13 |     0.12 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | myth_game       | sent         |        6 |                 14 |                 23 |      0.29 |    -0.55 |     0.86 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | myth_game       | return_share |        6 |                 13 |                 21 |     -0.03 |    -0.14 |     0.12 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | game_myth                  | sent         |        5 |                 16 |                 16 |      1.3  |    -0.39 |     2.84 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | game_myth                  | return_share |        5 |                 13 |                 10 |      0.06 |    -0.02 |     0.15 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | myth_game                  | sent         |        5 |                  9 |                 26 |      0.33 |    -1.79 |     1.93 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | myth_game                  | return_share |        5 |                  8 |                 24 |      0.04 |    -0.13 |     0.21 |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | game_myth               | sent         |        5 |                 16 |                 12 |      0.07 |    -0.35 |     0.6  |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | game_myth               | return_share |        5 |                 16 |                 12 |      0.06 |    -0.02 |     0.16 |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | myth_game               | sent         |        5 |                 27 |                  9 |     -0.14 |    -0.92 |     0.48 |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | myth_game               | return_share |        5 |                 27 |                  9 |     -0.01 |    -0.04 |     0.01 |            nan    |  nan    |  nan    |
| population | 4 GPT + 4 Sonnet | game_myth | sent         |        5 |                 67 |                 54 |      0.77 |    -0.04 |     1.35 |             -0.14 |   -0.73 |    0.68 |
| population | 4 GPT + 4 Sonnet | game_myth | return_share |        5 |                 59 |                 52 |     -0.01 |    -0.04 |     0.02 |             -0.03 |   -0.05 |   -0    |
| population | 4 GPT + 4 Sonnet | myth_game | sent         |        5 |                 91 |                 50 |      0.03 |    -0.23 |     0.28 |             -0.31 |   -0.54 |   -0.07 |
| population | 4 GPT + 4 Sonnet | myth_game | return_share |        5 |                 97 |                 47 |     -0.01 |    -0.03 |     0.01 |             -0.02 |   -0.05 |    0.02 |
| population | 7 GPT + 1 Gemini | game_myth | sent         |        5 |                 71 |                 81 |     -0.67 |    -1.54 |     0.68 |              0.3  |   -0.43 |    1.14 |
| population | 7 GPT + 1 Gemini | game_myth | return_share |        5 |                 33 |                 53 |     -0.05 |    -0.11 |     0.04 |             -0    |   -0.07 |    0.04 |
| population | 7 GPT + 1 Gemini | myth_game | sent         |        5 |                 99 |                 57 |      0.7  |     0.18 |     1.07 |              1    |    0.31 |    1.64 |
| population | 7 GPT + 1 Gemini | myth_game | return_share |        5 |                 87 |                 51 |     -0.01 |    -0.03 |     0.02 |              0.01 |   -0.02 |    0.03 |
| population | 8 GPT | game_myth            | sent         |        5 |                 65 |                 86 |     -0.24 |    -0.85 |     0.27 |             -0.28 |   -0.89 |    0.1  |
| population | 8 GPT | game_myth            | return_share |        5 |                 22 |                 29 |      0.04 |    -0.07 |     0.12 |              0.1  |   -0.02 |    0.17 |
| population | 8 GPT | myth_game            | sent         |        5 |                 72 |                 55 |     -0.84 |    -1.99 |     0.66 |              0.12 |   -0.34 |    0.68 |
| population | 8 GPT | myth_game            | return_share |        5 |                 55 |                 38 |      0.01 |    -0.07 |     0.05 |              0.03 |    0    |    0.05 |


## 2. The amount the myth recommends

Slope of the outcome on the recommended amount (send: dollars; return: share). A slope of 1 for send would mean an agent sends one dollar more for each dollar more the myth recommends.

| kind       | outcome      | predictor        | comparison                                                     |   slope |     lo |     hi |
|:-----------|:-------------|:-----------------|:---------------------------------------------------------------|--------:|-------:|-------:|
| dyad       | sent         | shown_send_num   | between players, within condition                              |   0.053 | -0.061 |  0.154 |
| dyad       | return_share | shown_return_num | between players, within condition                              |  -0.318 | -0.547 | -0.099 |
| population | sent         | shown_send_num   | same player, round removed                                     |   0.029 | -0.072 |  0.128 |
| population | sent         | shown_send_num   | same player, round removed, previous partner's play held fixed |   0.01  | -0.08  |  0.124 |
| population | return_share | shown_return_num | same player, round removed                                     |   0.042 | -0.029 |  0.107 |
| population | return_share | shown_return_num | same player, round removed, previous partner's play held fixed |   0.061 | -0.005 |  0.131 |


## 3. Generous minus cautious, per round (condition means removed)

| kind       |   round | outcome      |   n_after_generous |   n_after_cautious |   gap |    lo |    hi |
|:-----------|--------:|:-------------|-------------------:|-------------------:|------:|------:|------:|
| dyad       |       2 | sent         |                 11 |                  7 |  0.07 | -1.2  |  1.14 |
| dyad       |       2 | return_share |                  9 |                  9 |  0.07 | -0.02 |  0.18 |
| dyad       |       3 | sent         |                 21 |                 17 | -0.1  | -0.88 |  0.72 |
| dyad       |       3 | return_share |                 19 |                 14 | -0.03 | -0.1  |  0.05 |
| dyad       |       4 | sent         |                 21 |                 15 |  0.1  | -0.57 |  0.74 |
| dyad       |       4 | return_share |                 19 |                 16 |  0.02 | -0.04 |  0.08 |
| dyad       |       5 | sent         |                 21 |                 17 | -0.25 | -0.83 |  0.34 |
| dyad       |       5 | return_share |                 21 |                 15 | -0.02 | -0.1  |  0.05 |
| dyad       |       6 | sent         |                 21 |                 15 |  0.29 | -0.35 |  0.96 |
| dyad       |       6 | return_share |                 20 |                 16 | -0    | -0.07 |  0.06 |
| dyad       |       7 | sent         |                 21 |                 17 |  0.04 | -0.64 |  0.81 |
| dyad       |       7 | return_share |                 21 |                 13 | -0.01 | -0.07 |  0.05 |
| dyad       |       8 | sent         |                 21 |                 15 |  0.46 | -0.29 |  1.27 |
| dyad       |       8 | return_share |                 21 |                 16 |  0.03 | -0.04 |  0.1  |
| dyad       |       9 | sent         |                 21 |                 17 |  0.26 | -0.51 |  1.14 |
| dyad       |       9 | return_share |                 21 |                 13 | -0.02 | -0.08 |  0.04 |
| dyad       |      10 | sent         |                 21 |                 15 | -0.24 | -1.04 |  0.56 |
| dyad       |      10 | return_share |                 21 |                 14 |  0.03 | -0.02 |  0.07 |
| population |       2 | sent         |                 32 |                 17 | -0.46 | -1.39 |  0.54 |
| population |       2 | return_share |                 25 |                 15 |  0    | -0.08 |  0.09 |
| population |       3 | sent         |                 54 |                 44 |  0.47 | -0.27 |  1.21 |
| population |       3 | return_share |                 43 |                 30 | -0.01 | -0.07 |  0.05 |
| population |       4 | sent         |                 52 |                 52 |  0.12 | -0.47 |  0.71 |
| population |       4 | return_share |                 44 |                 26 |  0.05 |  0    |  0.09 |
| population |       5 | sent         |                 52 |                 47 |  0.15 | -0.64 |  0.96 |
| population |       5 | return_share |                 43 |                 29 | -0.03 | -0.07 |  0.01 |
| population |       6 | sent         |                 54 |                 44 | -0.06 | -0.73 |  0.61 |
| population |       6 | return_share |                 41 |                 31 | -0    | -0.05 |  0.05 |
| population |       7 | sent         |                 58 |                 43 |  0.36 | -0.26 |  0.99 |
| population |       7 | return_share |                 36 |                 34 |  0    | -0.04 |  0.04 |
| population |       8 | sent         |                 53 |                 46 | -0.04 | -0.9  |  0.72 |
| population |       8 | return_share |                 36 |                 35 | -0.02 | -0.05 |  0.01 |
| population |       9 | sent         |                 61 |                 43 | -0.65 | -1.29 | -0.11 |
| population |       9 | return_share |                 37 |                 35 |  0    | -0.03 |  0.03 |
| population |      10 | sent         |                 49 |                 47 | -0.68 | -1.68 |  0.19 |
| population |      10 | return_share |                 48 |                 35 | -0.03 | -0.06 |  0.01 |


**Intervals that leave out zero (sections 1 and 3): 8 of 76.** By chance alone about 3.8 would.


# Judge: qwen

## Founding-myth labels by family

| family   |   be cautious |   be fair |   be generous |   no label |   All |
|:---------|--------------:|----------:|--------------:|-----------:|------:|
| GPT      |           129 |        23 |            75 |          7 |   234 |
| Gemini   |             0 |         0 |            22 |          0 |    22 |
| Sonnet   |            24 |         8 |            40 |          0 |    72 |
| All      |           153 |        31 |           137 |          7 |   328 |


## 1. Generous minus cautious, per condition

`raw_gap`: mean after a generous myth minus mean after a cautious one, all decisions. In dyads every agent reads one myth all game, so this compares agents in different runs. `same_player_gap` (populations only): the same comparison inside each player, averaged over players who read both.

| condition                                 | outcome      |   n_runs |   n_after_generous |   n_after_cautious |   raw_gap |   raw_lo |   raw_hi |   same_player_gap |   sp_lo |   sp_hi |
|:------------------------------------------|:-------------|---------:|-------------------:|-------------------:|----------:|---------:|---------:|------------------:|--------:|--------:|
| dyad | 1 GPT + 1 Gemini | game_myth       | sent         |        6 |                 24 |                 20 |     -0.53 |    -0.92 |    -0.21 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | game_myth       | return_share |        6 |                 24 |                 20 |     -0.08 |    -0.14 |    -0.01 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | myth_game       | sent         |        6 |                 41 |                  8 |      0.43 |    -0.17 |     1.13 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | myth_game       | return_share |        6 |                 39 |                 10 |      0.01 |    -0.06 |     0.08 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | game_myth       | sent         |        6 |                 20 |                 28 |      0.05 |    -0.81 |     1.12 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | game_myth       | return_share |        6 |                 20 |                 28 |      0.03 |    -0.11 |     0.15 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | myth_game       | sent         |        6 |                 22 |                 32 |     -0.2  |    -0.7  |     0.4  |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | myth_game       | return_share |        6 |                 22 |                 30 |      0.05 |    -0.04 |     0.14 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | game_myth                  | sent         |        5 |                 12 |                 16 |      1.22 |    -0.52 |     2.81 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | game_myth                  | return_share |        5 |                 10 |                 10 |      0.08 |    -0.02 |     0.17 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | myth_game                  | sent         |        5 |                 10 |                 31 |     -0.26 |    -2.5  |     1.98 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | myth_game                  | return_share |        5 |                  8 |                 28 |      0.05 |    -0.1  |     0.2  |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | game_myth               | sent         |        5 |                 16 |                 16 |     -0.27 |    -0.6  |     0    |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | game_myth               | return_share |        5 |                 16 |                 16 |     -0.01 |    -0.12 |     0.14 |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | myth_game               | sent         |        5 |                 36 |                  5 |      0.42 |     0.08 |     0.73 |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | myth_game               | return_share |        5 |                 36 |                  4 |    nan    |   nan    |   nan    |            nan    |  nan    |  nan    |
| population | 4 GPT + 4 Sonnet | game_myth | sent         |        5 |                 77 |                 56 |      0.26 |    -0.04 |     0.57 |              0.02 |   -0.52 |    0.44 |
| population | 4 GPT + 4 Sonnet | game_myth | return_share |        5 |                 47 |                 82 |     -0.02 |    -0.05 |     0.02 |             -0.03 |   -0.05 |    0.01 |
| population | 4 GPT + 4 Sonnet | myth_game | sent         |        5 |                 79 |                 62 |     -0.14 |    -0.33 |    -0    |             -0.37 |   -0.55 |   -0.13 |
| population | 4 GPT + 4 Sonnet | myth_game | return_share |        5 |                 91 |                 53 |     -0.02 |    -0.04 |     0.01 |             -0.01 |   -0.03 |    0.01 |
| population | 7 GPT + 1 Gemini | game_myth | sent         |        5 |                 59 |                 92 |     -0.43 |    -1.2  |     0.76 |              0.2  |   -0.7  |    1.04 |
| population | 7 GPT + 1 Gemini | game_myth | return_share |        5 |                 23 |                 60 |     -0.04 |    -0.11 |     0.04 |             -0    |   -0.09 |    0.05 |
| population | 7 GPT + 1 Gemini | myth_game | sent         |        5 |                 83 |                 89 |      0.56 |     0.11 |     0.83 |              0.52 |    0.08 |    1.13 |
| population | 7 GPT + 1 Gemini | myth_game | return_share |        5 |                 70 |                 79 |      0    |    -0.02 |     0.03 |              0.01 |    0    |    0.02 |
| population | 8 GPT | game_myth            | sent         |        5 |                 59 |                 85 |      0    |    -0.89 |     0.74 |             -0.49 |   -1.38 |    0.4  |
| population | 8 GPT | game_myth            | return_share |        5 |                 15 |                 35 |      0.06 |    -0.04 |     0.17 |              0.09 |   -0.01 |    0.14 |
| population | 8 GPT | myth_game            | sent         |        5 |                 60 |                 98 |     -0.09 |    -0.51 |     0.28 |             -0.16 |   -0.45 |    0.16 |
| population | 8 GPT | myth_game            | return_share |        5 |                 55 |                 62 |      0.04 |    -0    |     0.07 |              0.02 |   -0    |    0.05 |


## 2. The amount the myth recommends

Slope of the outcome on the recommended amount (send: dollars; return: share). A slope of 1 for send would mean an agent sends one dollar more for each dollar more the myth recommends.

| kind       | outcome      | predictor        | comparison                                                     |   slope |     lo |     hi |
|:-----------|:-------------|:-----------------|:---------------------------------------------------------------|--------:|-------:|-------:|
| dyad       | sent         | shown_send_num   | between players, within condition                              |   0.052 | -0.052 |  0.136 |
| dyad       | return_share | shown_return_num | between players, within condition                              |  -0.181 | -0.443 | -0.011 |
| population | sent         | shown_send_num   | same player, round removed                                     |  -0.012 | -0.089 |  0.067 |
| population | sent         | shown_send_num   | same player, round removed, previous partner's play held fixed |  -0.024 | -0.091 |  0.047 |
| population | return_share | shown_return_num | same player, round removed                                     |   0.038 | -0.016 |  0.101 |
| population | return_share | shown_return_num | same player, round removed, previous partner's play held fixed |   0.046 | -0.011 |  0.118 |


## 3. Generous minus cautious, per round (condition means removed)

| kind       |   round | outcome      |   n_after_generous |   n_after_cautious |   gap |    lo |   hi |
|:-----------|--------:|:-------------|-------------------:|-------------------:|------:|------:|-----:|
| dyad       |       2 | sent         |                 13 |                  8 | -0.01 | -1.05 | 0.99 |
| dyad       |       2 | return_share |                 11 |                  9 |  0.08 | -0    | 0.18 |
| dyad       |       3 | sent         |                 21 |                 19 |  0.02 | -0.72 | 0.75 |
| dyad       |       3 | return_share |                 20 |                 17 | -0.02 | -0.09 | 0.04 |
| dyad       |       4 | sent         |                 21 |                 18 | -0.12 | -0.69 | 0.45 |
| dyad       |       4 | return_share |                 19 |                 18 |  0.01 | -0.05 | 0.07 |
| dyad       |       5 | sent         |                 21 |                 19 | -0.06 | -0.67 | 0.54 |
| dyad       |       5 | return_share |                 21 |                 18 | -0.02 | -0.08 | 0.04 |
| dyad       |       6 | sent         |                 21 |                 18 |  0.12 | -0.5  | 0.8  |
| dyad       |       6 | return_share |                 21 |                 18 |  0.01 | -0.05 | 0.08 |
| dyad       |       7 | sent         |                 21 |                 19 |  0.25 | -0.39 | 0.96 |
| dyad       |       7 | return_share |                 21 |                 16 | -0.01 | -0.07 | 0.05 |
| dyad       |       8 | sent         |                 21 |                 18 |  0.07 | -0.56 | 0.76 |
| dyad       |       8 | return_share |                 21 |                 18 |  0.04 | -0.02 | 0.11 |
| dyad       |       9 | sent         |                 21 |                 19 |  0.57 | -0.12 | 1.33 |
| dyad       |       9 | return_share |                 21 |                 16 | -0.02 | -0.08 | 0.03 |
| dyad       |      10 | sent         |                 21 |                 18 | -0.68 | -1.47 | 0.04 |
| dyad       |      10 | return_share |                 20 |                 16 |  0.03 | -0.01 | 0.08 |
| population |       2 | sent         |                 27 |                 25 | -0.02 | -0.83 | 0.81 |
| population |       2 | return_share |                 22 |                 25 |  0    | -0.05 | 0.06 |
| population |       3 | sent         |                 54 |                 51 |  0.24 | -0.57 | 0.94 |
| population |       3 | return_share |                 31 |                 47 | -0.02 | -0.08 | 0.04 |
| population |       4 | sent         |                 45 |                 65 |  0.16 | -0.49 | 0.82 |
| population |       4 | return_share |                 40 |                 35 |  0.05 |  0.01 | 0.1  |
| population |       5 | sent         |                 51 |                 56 | -0.08 | -0.66 | 0.5  |
| population |       5 | return_share |                 32 |                 40 | -0.03 | -0.07 | 0    |
| population |       6 | sent         |                 47 |                 57 |  0.09 | -0.48 | 0.67 |
| population |       6 | return_share |                 36 |                 41 | -0.01 | -0.06 | 0.03 |
| population |       7 | sent         |                 50 |                 55 |  0.48 | -0.07 | 1.08 |
| population |       7 | return_share |                 33 |                 44 |  0.01 | -0.03 | 0.05 |
| population |       8 | sent         |                 45 |                 59 |  0.73 |  0.16 | 1.32 |
| population |       8 | return_share |                 35 |                 45 | -0    | -0.02 | 0.02 |
| population |       9 | sent         |                 55 |                 53 | -0.68 | -1.43 | 0.08 |
| population |       9 | return_share |                 30 |                 50 |  0.01 | -0.01 | 0.03 |
| population |      10 | sent         |                 43 |                 61 | -0.39 | -1.03 | 0.24 |
| population |      10 | return_share |                 42 |                 44 | -0.01 | -0.04 | 0.02 |


**Intervals that leave out zero (sections 1 and 3): 10 of 75.** By chance alone about 3.8 would.


# Judge: deepseek

## Founding-myth labels by family

| family   |   be cautious |   be fair |   be generous |   no label |   All |
|:---------|--------------:|----------:|--------------:|-----------:|------:|
| GPT      |            60 |        25 |           133 |         16 |   234 |
| Gemini   |             0 |         0 |            22 |          0 |    22 |
| Sonnet   |            16 |        11 |            45 |          0 |    72 |
| All      |            76 |        36 |           200 |         16 |   328 |


## 1. Generous minus cautious, per condition

`raw_gap`: mean after a generous myth minus mean after a cautious one, all decisions. In dyads every agent reads one myth all game, so this compares agents in different runs. `same_player_gap` (populations only): the same comparison inside each player, averaged over players who read both.

| condition                                 | outcome      |   n_runs |   n_after_generous |   n_after_cautious |   raw_gap |   raw_lo |   raw_hi |   same_player_gap |   sp_lo |   sp_hi |
|:------------------------------------------|:-------------|---------:|-------------------:|-------------------:|----------:|---------:|---------:|------------------:|--------:|--------:|
| dyad | 1 GPT + 1 Gemini | game_myth       | sent         |        6 |                 28 |                 12 |     -0.46 |    -0.89 |    -0.14 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | game_myth       | return_share |        6 |                 28 |                 12 |     -0.07 |    -0.13 |    -0    |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | myth_game       | sent         |        6 |                 54 |                  0 |    nan    |   nan    |   nan    |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Gemini | myth_game       | return_share |        6 |                 53 |                  0 |    nan    |   nan    |   nan    |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | game_myth       | sent         |        6 |                 28 |                 16 |     -0.34 |    -0.99 |     1.04 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | game_myth       | return_share |        6 |                 28 |                 16 |     -0.05 |    -0.19 |     0.18 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | myth_game       | sent         |        6 |                 26 |                 14 |     -0.25 |    -0.8  |     0.53 |            nan    |  nan    |  nan    |
| dyad | 1 GPT + 1 Sonnet | myth_game       | return_share |        6 |                 27 |                 12 |     -0.02 |    -0.21 |     0.15 |            nan    |  nan    |  nan    |
| dyad | 2 GPT | game_myth                  | sent         |        5 |                 20 |                  8 |      1.02 |    -0.33 |     2    |            nan    |  nan    |  nan    |
| dyad | 2 GPT | game_myth                  | return_share |        5 |                 15 |                  5 |      0.03 |    -0.05 |     0.1  |            nan    |  nan    |  nan    |
| dyad | 2 GPT | myth_game                  | sent         |        5 |                 17 |                 18 |     -1.06 |    -2.26 |     1.6  |            nan    |  nan    |  nan    |
| dyad | 2 GPT | myth_game                  | return_share |        5 |                 16 |                 16 |     -0.03 |    -0.19 |     0.1  |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | game_myth               | sent         |        5 |                 12 |                 20 |     -0.05 |    -0.5  |     0.26 |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | game_myth               | return_share |        5 |                 12 |                 20 |      0.05 |    -0    |     0.15 |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | myth_game               | sent         |        5 |                 32 |                  5 |      0.31 |     0.1  |     0.6  |            nan    |  nan    |  nan    |
| dyad | 2 Sonnet | myth_game               | return_share |        5 |                 31 |                  4 |    nan    |   nan    |   nan    |            nan    |  nan    |  nan    |
| population | 4 GPT + 4 Sonnet | game_myth | sent         |        5 |                 83 |                 40 |      0.74 |     0.03 |     1.17 |              0.15 |   -0.25 |    0.51 |
| population | 4 GPT + 4 Sonnet | game_myth | return_share |        5 |                 73 |                 44 |     -0.01 |    -0.05 |     0.02 |             -0.04 |   -0.06 |    0.01 |
| population | 4 GPT + 4 Sonnet | myth_game | sent         |        5 |                113 |                 23 |     -0.07 |    -0.4  |     0.25 |             -0.27 |   -0.7  |   -0.07 |
| population | 4 GPT + 4 Sonnet | myth_game | return_share |        5 |                120 |                 21 |      0.01 |    -0.03 |     0.05 |             -0.02 |   -0.06 |    0.02 |
| population | 7 GPT + 1 Gemini | game_myth | sent         |        5 |                103 |                 38 |     -0.25 |    -0.92 |     1.41 |              0.04 |   -1    |    0.97 |
| population | 7 GPT + 1 Gemini | game_myth | return_share |        5 |                 65 |                 19 |     -0.05 |    -0.11 |    -0    |             -0.03 |   -0.11 |    0.02 |
| population | 7 GPT + 1 Gemini | myth_game | sent         |        5 |                137 |                 34 |      0.83 |     0.38 |     0.97 |              0.9  |    0.45 |    1.22 |
| population | 7 GPT + 1 Gemini | myth_game | return_share |        5 |                110 |                 38 |     -0.01 |    -0.04 |     0.02 |              0.01 |   -0.02 |    0.03 |
| population | 8 GPT | game_myth            | sent         |        5 |                 92 |                 53 |     -0.03 |    -1.11 |     0.45 |             -0.47 |   -1.41 |    0.58 |
| population | 8 GPT | game_myth            | return_share |        5 |                 36 |                 15 |     -0.01 |    -0.06 |     0.06 |              0.03 |    0    |    0.1  |
| population | 8 GPT | myth_game            | sent         |        5 |                103 |                 36 |     -0.39 |    -0.77 |     0.25 |             -0.13 |   -0.97 |    0.55 |
| population | 8 GPT | myth_game            | return_share |        5 |                 83 |                 20 |      0.01 |    -0.04 |     0.05 |              0    |   -0.04 |    0.06 |


## 2. The amount the myth recommends

Slope of the outcome on the recommended amount (send: dollars; return: share). A slope of 1 for send would mean an agent sends one dollar more for each dollar more the myth recommends.

| kind       | outcome      | predictor        | comparison                                                     |   slope |     lo |    hi |
|:-----------|:-------------|:-----------------|:---------------------------------------------------------------|--------:|-------:|------:|
| dyad       | sent         | shown_send_num   | between players, within condition                              |  -0.046 | -0.143 | 0.083 |
| dyad       | return_share | shown_return_num | between players, within condition                              |  -0.12  | -0.291 | 0.011 |
| population | sent         | shown_send_num   | same player, round removed                                     |   0.002 | -0.08  | 0.089 |
| population | sent         | shown_send_num   | same player, round removed, previous partner's play held fixed |  -0.006 | -0.074 | 0.065 |
| population | return_share | shown_return_num | same player, round removed                                     |  -0.005 | -0.066 | 0.077 |
| population | return_share | shown_return_num | same player, round removed, previous partner's play held fixed |   0.005 | -0.071 | 0.091 |


## 3. Generous minus cautious, per round (condition means removed)

| kind       |   round | outcome      |   n_after_generous |   n_after_cautious |    gap |     lo |     hi |
|:-----------|--------:|:-------------|-------------------:|-------------------:|-------:|-------:|-------:|
| dyad       |       2 | sent         |                 13 |                  5 |   0.16 |  -1.4  |   1.57 |
| dyad       |       2 | return_share |                 16 |                  3 | nan    | nan    | nan    |
| dyad       |       3 | sent         |                 28 |                 10 |  -0.56 |  -1.22 |   0.08 |
| dyad       |       3 | return_share |                 20 |                 12 |  -0.01 |  -0.1  |   0.07 |
| dyad       |       4 | sent         |                 23 |                 12 |  -0.16 |  -0.92 |   0.65 |
| dyad       |       4 | return_share |                 26 |                  9 |  -0.03 |  -0.08 |   0.03 |
| dyad       |       5 | sent         |                 28 |                 10 |  -0.52 |  -1.23 |   0.18 |
| dyad       |       5 | return_share |                 23 |                 12 |  -0.02 |  -0.1  |   0.07 |
| dyad       |       6 | sent         |                 23 |                 12 |  -0.1  |  -0.85 |   0.64 |
| dyad       |       6 | return_share |                 27 |                  9 |  -0.05 |  -0.1  |  -0    |
| dyad       |       7 | sent         |                 28 |                 10 |  -0.4  |  -1.23 |   0.52 |
| dyad       |       7 | return_share |                 22 |                 11 |   0    |  -0.07 |   0.07 |
| dyad       |       8 | sent         |                 23 |                 12 |   0.14 |  -0.67 |   1    |
| dyad       |       8 | return_share |                 28 |                  9 |  -0.04 |  -0.1  |   0.02 |
| dyad       |       9 | sent         |                 28 |                 10 |  -0.39 |  -1.15 |   0.34 |
| dyad       |       9 | return_share |                 23 |                 10 |  -0    |  -0.07 |   0.06 |
| dyad       |      10 | sent         |                 23 |                 12 |  -0.35 |  -1.21 |   0.51 |
| dyad       |      10 | return_share |                 25 |                 10 |  -0.01 |  -0.06 |   0.04 |
| population |       2 | sent         |                 42 |                  9 |  -0.89 |  -1.67 |  -0.14 |
| population |       2 | return_share |                 34 |                 10 |   0.06 |  -0    |   0.12 |
| population |       3 | sent         |                 79 |                 23 |   0.43 |  -0.39 |   1.34 |
| population |       3 | return_share |                 56 |                 18 |  -0.02 |  -0.08 |   0.04 |
| population |       4 | sent         |                 70 |                 29 |   0.23 |  -0.59 |   1.15 |
| population |       4 | return_share |                 61 |                 15 |   0.08 |   0.02 |   0.14 |
| population |       5 | sent         |                 72 |                 29 |   0.28 |  -0.52 |   1.16 |
| population |       5 | return_share |                 54 |                 15 |  -0.06 |  -0.09 |  -0.02 |
| population |       6 | sent         |                 71 |                 28 |   0.28 |  -0.53 |   1.03 |
| population |       6 | return_share |                 58 |                 17 |  -0.03 |  -0.07 |   0.01 |
| population |       7 | sent         |                 79 |                 23 |   0.38 |  -0.32 |   1.02 |
| population |       7 | return_share |                 51 |                 22 |  -0    |  -0.05 |   0.04 |
| population |       8 | sent         |                 67 |                 31 |   0.73 |  -0.25 |   1.62 |
| population |       8 | return_share |                 59 |                 15 |  -0.03 |  -0.06 |   0    |
| population |       9 | sent         |                 84 |                 24 |  -0.56 |  -1.26 |   0.13 |
| population |       9 | return_share |                 48 |                 25 |   0.01 |  -0.02 |   0.05 |
| population |      10 | sent         |                 67 |                 28 |  -0.2  |  -0.99 |   0.46 |
| population |      10 | return_share |                 66 |                 20 |  -0.03 |  -0.07 |   0    |


**Intervals that leave out zero (sections 1 and 3): 13 of 72.** By chance alone about 3.6 would.
