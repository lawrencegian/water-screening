# Drinking Water Screening System

A machine learning web app that screens water readings (pH, TDS, turbidity, temperature) and predicts whether the water looks like **treated drinking water** or **water that needs treatment**. Built as a Machine Learning final project.

> This is a screening aid, not an official water test. It does not replace laboratory testing or official drinking-water standards.

## What it does
- **Check a sample:** enter four readings and get a result, a confidence value, an explanation of which readings drove it, and a comparison with a simple TDS rule.
- **Screen a CSV:** predict many samples at once and download the results.
- **History:** every manual check is saved locally.
- **About the model:** evaluation results, charts and limitations.
- Readings far outside the range the model learned from show **Unreliable** instead of a verdict.

## Dataset
- **Water Quality Dataset from Water Sources in Kenya**, Mendeley Data, Version 1, published 1 April 2026 (collected February to March 2026).
- DOI: https://doi.org/10.17632/575ctg3nnr.1 (license: CC BY 4.0)
- 100,800 readings, 4 features, label = Safe (treated or bottled water) or Unsafe (river, borehole or sea water).
- The original file is an Apple Numbers file. `kenya_water_quality.csv` is a CSV conversion of it, with the original row order kept. Do not re-sort it, because `train.py` splits by blocks of 2,520 rows.
- Labels come from the water source type, not laboratory tests.

## Method
- Task: binary classification (Unsafe = positive class).
- Split: 80,640 training rows and 20,160 test rows, holding out whole blocks because neighbouring rows are nearly identical.
- Models: majority-class baseline, TDS threshold rule, Logistic Regression, Decision Tree, Random Forest (class-weighted).
- Saved model: Logistic Regression, chosen by grouped cross-validation on the training data only.

| Model | Accuracy | F1 (Unsafe) | Missed unsafe (of 15,120) |
|---|---|---|---|
| Majority class | 0.750 | 0.857 | 0 |
| TDS rule (> 204 ppm) | 0.998 | 0.999 | 40 |
| Logistic Regression | 0.999 | 0.999 | 27 |
| Decision Tree | 1.000 | 1.000 | 2 |
| Random Forest | 1.000 | 1.000 | 2 |

The task is easy, so every model scores near 100%. The trained models hold up better than the TDS rule when readings are noisy (see the About tab).

## Run it
```
pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```
`train.py` creates `model.joblib`, `model_meta.json`, `results.json` and two charts. Re-running it on your machine avoids version mismatches with the saved model.

## Files
| File | Purpose |
|---|---|
| `train.py` | Trains, evaluates and saves the model |
| `app.py` | Streamlit dashboard |
| `kenya_water_quality.csv` | The dataset |
| `model.joblib`, `model_meta.json`, `results.json` | Saved model, its settings and results |
| `.streamlit/config.toml` | Dark theme |

## Limitations
- Labels come from the water source, not lab tests, so the tool does not detect specific contaminants.
- The task is easy: one TDS rule already scores 99.8% accuracy.
- Neighbouring rows are highly correlated, and the file is organised in regular blocks.
- Not tested on local water or other sensors.
