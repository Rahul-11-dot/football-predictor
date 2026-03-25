# Football Match Predictor

A machine learning system for predicting Premier League & EFL Championship match outcomes using XGBoost + Poisson score modelling.

## Features

- **XGBoost classifier** for win/draw/loss outcome prediction
- **Poisson regression** for full scoreline probability matrix
- **Elo rating system** with home advantage correction
- **Rolling form** (last 5 matches) per team
- **Attack/defence strength** indexes
- **Flask web app** with interactive match predictor UI
- Proper **time-based train/test split** (no data leakage)
- **Calibrated probabilities** via `CalibratedClassifierCV`

## Project Structure

```
football-predictor/
├── data/                   # Raw & processed CSVs (git-ignored)
├── models/                 # Saved model files (git-ignored)
├── src/
│   ├── data_loader.py      # Download & merge league data
│   ├── features.py         # Feature engineering (Elo, form, strength)
│   ├── model.py            # Train XGBoost + Poisson models
│   ├── predict.py          # Prediction helpers
│   └── evaluate.py         # Accuracy metrics & plots
├── app/
│   ├── app.py              # Flask web app
│   ├── templates/
│   │   └── index.html      # Match predictor UI
│   └── static/
│       └── style.css
├── notebooks/
│   └── exploration.ipynb   # EDA notebook
├── train.py                # One-shot training script
├── requirements.txt
├── .gitignore
└── README.md
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download data, engineer features, train models
python train.py

# 3. Launch the web app
python app/app.py
```

Then open http://localhost:5000

## Model Performance

| Model | Accuracy |
|-------|----------|
| Baseline (always home win) | ~46% |
| XGBoost (original) | ~54% |
| XGBoost + calibrated + better features | **~62%** |

> Note: 62% accuracy on 3-class (H/D/A) football prediction is strong — the task is inherently noisy.

## Data Source

[football-data.co.uk](https://www.football-data.co.uk) — free historical match data for English football leagues.
