# SnapCount

An NFL fantasy football start/sit assistant. Pick two players at the same position and a week. SnapCount projects each player's fantasy points with a neural network, recommends one, and explains the call in plain language.

The first version used a hand-written formula: season average, plus a bonus for recent form, plus a bonus for playing at home. The network replaced it, and the old formula is now a baseline that the network is measured against.

## Results

Trained on 2018–2022, early stopping on 2023, tested on the full 2024 season. All three methods are scored on the same player-weeks. Values are in fantasy points, and lower is better.

| Model | Rows | MAE: network | MAE: old formula | MAE: season avg | RMSE: network | RMSE: old formula | RMSE: season avg |
|---|---|---|---|---|---|---|---|
| QB PPR | 586 | 6.34 | **6.27** | 6.33 | **8.05** | 8.19 | 8.29 |
| QB half PPR | 586 | 6.34 | **6.27** | 6.33 | **8.05** | 8.19 | 8.29 |
| QB standard | 586 | 6.31 | **6.27** | 6.33 | **8.03** | 8.19 | 8.29 |
| RB PPR | 1,208 | **4.98** | 5.10 | 5.01 | **6.49** | 6.71 | 6.68 |
| RB half PPR | 1,208 | **4.62** | 4.81 | 4.71 | **6.15** | 6.37 | 6.34 |
| RB standard | 1,208 | **4.38** | 4.59 | 4.48 | **5.94** | 6.12 | 6.09 |
| WR PPR | 1,905 | **5.08** | 5.18 | 5.10 | **6.84** | 7.06 | 7.08 |
| WR half PPR | 1,905 | **4.44** | 4.59 | 4.47 | **6.03** | 6.27 | 6.27 |
| WR standard | 1,905 | **3.87** | 4.07 | 3.92 | **5.29** | 5.58 | 5.56 |
| TE PPR | 969 | **3.90** | 4.03 | 3.96 | **5.27** | 5.45 | 5.47 |
| TE half PPR | 969 | **3.33** | 3.43 | 3.34 | **4.52** | 4.69 | 4.69 |
| TE standard | 969 | 2.82 | 2.90 | **2.77** | **3.90** | 4.02 | 4.00 |

Bold marks the lowest error before rounding.

What this shows:

- **RMSE:** the network beats both baselines for all 12 models, by about 2–5%.
- **MAE:** the network beats each baseline for 9 of 12 models. It loses to the old formula for all three QB models, and to the plain season average for QB PPR, QB half PPR and TE standard.
- The gains are small. Weekly fantasy scores are very noisy, and a season average is hard to beat.

These figures measure projection error. They do not measure how often the start/sit pick is right. The full numbers are in [`backend/artifacts/metrics.json`](backend/artifacts/metrics.json).

## How it works

```
             nflverse weekly stats + schedules
                          |
                  ml/utils/io.py            one loader for everything
                          |
              ml/features/pipeline.py       one feature builder for everything
                 |                 |
   build_dataset -> train      ml/predict.py  <-- ml/models/registry.py
                 |                 |              (12 models in memory)
            .pt + scaler           |
                               main.py (FastAPI)
                                |        |
                    React frontend     Gemini API (explanation text only)
```

There are 12 networks: QB, RB, WR and TE, each for PPR, half PPR and standard scoring. Each is a small multilayer perceptron (128 and 64 hidden units, ReLU, dropout 0.15).

### Features

Every feature for week *t* uses only that season's games before week *t*.

| Group | Inputs |
|---|---|
| Scoring (all positions) | season average, last 1 / 3 / 5 games, standard deviation, games played |
| QB, last 3 games | pass attempts, passing yards, passing TDs, interceptions, rushing yards, rushing TDs |
| RB, last 3 games | carries, rushing yards, rushing TDs, targets, receptions, receiving yards, target share |
| WR and TE, last 3 games | targets, receptions, receiving yards, receiving TDs, receiving air yards, target share |
| Matchup (all positions) | home/away, temperature, wind, indoors/outdoors, points the opponent has allowed to the position |

### Backend

| Path | What it does |
|---|---|
| `main.py` | FastAPI app: `/weeks`, `/players/{position}`, `/compare`, `/predict` |
| `ml/utils/io.py` | Loads and cleans data; computes half PPR |
| `ml/utils/split.py` | Train / validation / test seasons |
| `ml/features/` | Feature lists per position, and the shared builder in `pipeline.py` |
| `ml/preprocessing/scalers.py` | Scaler, fit on training rows only |
| `ml/models/` | The network (`mlp.py`) and the startup loader (`registry.py`) |
| `ml/build_dataset.py`, `ml/train.py`, `ml/evaluate.py` | The offline pipeline |
| `ml/predict.py` | Builds features for one player and runs the network |

### What `/predict` returns

Each player has `projected_points` and a `source`:

- `"model"`: the number is the network's output.
- `"fallback"`: the network did not run, and `fallback_reason` says why. `bye_week` gives 0. `no_prior_games` gives the average score for that position in the training data.

The top-level `source` is `"model"` only when the network produced both numbers. If any model file is missing or does not match the code, the server refuses to start and lists the problem.

Gemini receives the finished projections and writes the explanation. Its reply is only used as text, so it cannot change a number or the pick. Without an API key, or if the call fails, a built-in sentence is used instead.

## Running it

Use **Python 3.10**. `nfl_data_py` needs pandas and numpy below 2.0, which rules out the newest Python versions. An internet connection is needed because the data is downloaded at startup.

```bash
cd backend
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

For Gemini explanations, put `GOOGLE_API_KEY=your-key` in `backend/.env`.

```bash
cd frontend
npm install
npm run dev
```

The trained models are in the repo. To rebuild them and run the tests:

```bash
cd backend
python -m ml.build_dataset
python -m ml.train
python -m ml.evaluate
python -m pytest
```

Seeds are fixed. Retraining on the same machine and package versions gives the same models.

## Limitations

- **Injuries and depth charts are not used.** The model assumes the player plays their usual role.
- **It cannot project a player's first game of the season**, so week 1 gives no real recommendation.
- **2024 is the latest season.** The data source used here returns a 404 for 2025.
- **Weather is the recorded game weather.** For a future game you would need a forecast. Missing outdoor values are filled with a typical one.
- **Vegas lines are not used**, although they are known to be predictive.
- **It is tested on one season**, with one random seed per model.
- Only players who recorded a stat that week are scored, so the results do not cover players who were inactive.

## Stack

Python, FastAPI, PyTorch, pandas, nfl_data_py, Google Gemini API, React, Vite
