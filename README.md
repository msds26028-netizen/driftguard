# 🛡️ DriftGuard: ML Model Monitoring

**DriftGuard** is an AI-based data science tool that monitors a deployed machine learning model. A model is trained on past data, but real-world data keeps changing after deployment. DriftGuard detects this **data drift**, measures how much it hurts the model, and gives a clear verdict: **OK**, **WATCH** or **RETRAIN**, with the reasons in plain language.

**Author:** Muhammad Junaid Shabir (MSDS26028), MS Data Science, Information Technology University (ITU) Lahore
**Course:** Tools & Techniques for Data Science, Term Project (Data Science / AI Tool)

- **Live demo (runs in the browser):** https://junaid003-driftguard.static.hf.space
- **Demo video:** see the YouTube link in the course submission

![Healthy scenario](docs/healthy.png)

## What it does

The demo uses a bank's **loan-default model**. It is trained on 3,000 past loan applications (reference data) and then checked against a new batch of production applications.

| Step | What DriftGuard does | Techniques |
|---|---|---|
| 1. Detect | Checks every feature for drift between training and production data | Population Stability Index (PSI), Kolmogorov-Smirnov test (numeric), chi-square test (categorical) |
| 2. Confirm | Trains a classifier to tell old rows from new rows; if it can, the data has changed | Adversarial validation with a Random Forest (3-fold CV ROC-AUC) and feature importance |
| 3. Measure | Scores the trained model on a reference holdout and on production data | ROC-AUC, accuracy, macro-F1, predicted vs actual default rate |
| 4. Decide | Combines the evidence into one verdict with reasons | OK / WATCH / RETRAIN rules |

PSI thresholds: below 0.1 stable, 0.1 to 0.25 moderate, 0.25 or more major.

## Scenarios

Pick a preset in the sidebar, or tune the drift yourself with the sliders (income change, credit-score shift, new-region share, online share, concept drift, batch size).

| Scenario | What changes | Result |
|---|---|---|
| No drift (healthy) | Nothing | **OK**: all features stable, adversarial AUC 0.50 |
| Economic downturn | Incomes -25%, credit scores -45 points | **RETRAIN**: major drift in credit score, income and loan amount; adversarial AUC 0.76 |
| New market launch | Expansion to Quetta, 70% online applications | **RETRAIN**: major drift in region and channel |
| Silent concept drift | Inputs unchanged, default risk rises | **RETRAIN**: no feature drift, but the actual default rate jumps from 42% to 62% while the model still predicts about 46% |

The last scenario is the key one: ordinary drift checks see nothing, but DriftGuard still catches the problem from the gap between predictions and reality.

![Feature drift](docs/feature_drift.png)

![Concept drift](docs/concept_drift.png)

## Project structure

```
driftguard/
├── app.py              # Streamlit dashboard
├── drift.py            # data simulation, drift statistics, adversarial validation, model impact, verdict
├── tests/
│   └── test_drift.py   # 7 automated tests
├── index.html          # in-browser version (stlite) used for the live demo
├── docs/               # screenshots
├── requirements.txt
└── LICENSE
```

## Run it locally

```bash
git clone https://github.com/msds26028-netizen/driftguard.git
cd driftguard
pip install -r requirements.txt
streamlit run app.py
```

Run the tests:

```bash
pytest -q
```

All 7 tests pass: PSI on identical and shifted data, the simulated data schema, and the expected verdict for each of the four scenarios.

## Tech stack

Python, Streamlit, pandas, NumPy, SciPy, scikit-learn, Plotly, pytest.

## Notes

The loan data is synthetic, generated in `drift.py` so that each kind of drift can be switched on and off and the tool's behaviour can be checked. The same functions work on any reference and production DataFrame with the same columns.

## License

MIT
