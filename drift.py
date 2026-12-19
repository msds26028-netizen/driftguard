"""DriftGuard core: data simulation, drift statistics, adversarial validation and model impact."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

NUM = ["income_k", "age", "loan_amount_k", "credit_score", "employment_years", "debt_ratio"]
CAT = ["region", "channel"]
TARGET = "default"


def make_loans(n=3000, seed=0, income_shift=0.0, credit_shift=0.0, new_region_share=0.0,
               online_share=0.3, concept_shift=0.0) -> pd.DataFrame:
    """Synthetic loan applications. Shift arguments simulate production drift."""
    r = np.random.default_rng(seed)
    income = r.lognormal(np.log(90), 0.45, n) * (1 + income_shift)
    age = r.normal(36, 9, n).clip(21, 70)
    loan = (income * r.uniform(0.5, 2.5, n)).round(1)
    credit = (r.normal(660, 60, n) + credit_shift).clip(300, 850)
    emp = r.gamma(2.2, 3.0, n).clip(0, 40).round(1)
    debt = r.beta(2, 5, n)
    regions = ["Lahore", "Karachi", "Islamabad", "Faisalabad"]
    p = np.array([0.35, 0.35, 0.2, 0.1]) * (1 - new_region_share)
    region = r.choice(regions + ["Quetta"], n, p=list(p) + [new_region_share])
    channel = r.choice(["Branch", "Online"], n, p=[1 - online_share, online_share])
    z = (-1.0 - 0.012 * (credit - 660) - 0.008 * (income - 90) + 2.2 * debt + 0.004 * (loan - income)
         - 0.04 * emp + 0.4 * (channel == "Online") + concept_shift * (1 + (region == "Quetta")))
    y = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({"income_k": income.round(1), "age": age.round(0), "loan_amount_k": loan,
                         "credit_score": credit.round(0), "employment_years": emp, "debt_ratio": debt.round(3),
                         "region": region, "channel": channel, TARGET: y})


SCENARIOS = {
    "No drift (healthy)": dict(),
    "Economic downturn": dict(income_shift=-0.25, credit_shift=-45, concept_shift=0.6),
    "New market launch": dict(new_region_share=0.35, online_share=0.7, concept_shift=0.4),
    "Silent concept drift": dict(concept_shift=1.0),
}


def psi(ref, cur, bins=10) -> float:
    """Population Stability Index with quantile bins from the reference data."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def psi_cat(ref, cur) -> float:
    cats = sorted(set(ref) | set(cur))
    a = pd.Series(ref).value_counts(normalize=True).reindex(cats, fill_value=0).clip(1e-4).values
    b = pd.Series(cur).value_counts(normalize=True).reindex(cats, fill_value=0).clip(1e-4).values
    return float(np.sum((b - a) * np.log(b / a)))


def severity(p: float) -> str:
    return "Major" if p >= 0.25 else "Moderate" if p >= 0.1 else "Stable"


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, num=NUM, cat=CAT) -> pd.DataFrame:
    """Per-feature drift: PSI plus KS test (numeric) or chi-square test (categorical)."""
    rows = []
    for c in num:
        ks = stats.ks_2samp(ref[c], cur[c])
        p = psi(ref[c], cur[c])
        rows.append({"feature": c, "type": "numeric", "test": "Kolmogorov-Smirnov", "statistic": ks.statistic,
                     "p_value": ks.pvalue, "psi": p, "severity": severity(p),
                     "ref_mean": ref[c].mean(), "cur_mean": cur[c].mean()})
    for c in cat:
        cats = sorted(set(ref[c]) | set(cur[c]))
        table = np.array([ref[c].value_counts().reindex(cats, fill_value=0),
                          cur[c].value_counts().reindex(cats, fill_value=0)])
        chi = stats.chi2_contingency(table)
        p = psi_cat(ref[c], cur[c])
        rows.append({"feature": c, "type": "categorical", "test": "Chi-square", "statistic": chi[0],
                     "p_value": chi[1], "psi": p, "severity": severity(p),
                     "ref_mean": np.nan, "cur_mean": np.nan})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def encode(df: pd.DataFrame, cat=CAT, columns=None) -> pd.DataFrame:
    X = pd.get_dummies(df, columns=[c for c in cat if c in df.columns], dtype=float)
    return X.reindex(columns=columns, fill_value=0.0) if columns is not None else X


def adversarial_validation(ref: pd.DataFrame, cur: pd.DataFrame, features, seed=0) -> dict:
    """Train a classifier to tell reference rows from production rows.
    AUC near 0.5 means the two datasets look the same; near 1.0 means strong drift."""
    both = pd.concat([ref[features], cur[features]], ignore_index=True)
    X = encode(both)
    y = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=seed)
    auc = cross_val_score(clf, X, y, cv=3, scoring="roc_auc").mean()
    clf.fit(X, y)
    imp = (pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False).head(8)
           .rename("importance").reset_index().rename(columns={"index": "feature"}))
    return {"auc": float(auc), "importance": imp}


def model_impact(ref: pd.DataFrame, cur: pd.DataFrame, features, target=TARGET, seed=0) -> dict:
    """Train on reference data, then compare performance on a reference holdout vs production."""
    tr, te = train_test_split(ref, test_size=0.3, random_state=seed, stratify=ref[target])
    Xtr = encode(tr[features]); cols = Xtr.columns
    model = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced",
                                   random_state=seed).fit(Xtr, tr[target])
    out = {}
    for name, d in [("Reference (holdout)", te), ("Production", cur)]:
        X = encode(d[features], columns=cols)
        pr = model.predict_proba(X)[:, 1]
        yhat = (pr >= 0.5).astype(int)
        out[name] = {"accuracy": accuracy_score(d[target], yhat), "macro_f1": f1_score(d[target], yhat, average="macro"),
                     "roc_auc": roc_auc_score(d[target], pr) if d[target].nunique() > 1 else np.nan,
                     "predicted_default_rate": yhat.mean(), "actual_default_rate": d[target].mean()}
    res = pd.DataFrame(out).T
    return {"table": res, "auc_drop": float(res.loc["Reference (holdout)", "roc_auc"] - res.loc["Production", "roc_auc"])}


def verdict(drift: pd.DataFrame, adv_auc: float, impact: dict | None) -> tuple[str, list[str]]:
    """Plain-language decision: OK / Watch / Retrain, with reasons."""
    major = drift[drift.severity == "Major"].feature.tolist()
    moderate = drift[drift.severity == "Moderate"].feature.tolist()
    reasons = []
    if major: reasons.append(f"Major drift (PSI ≥ 0.25) in: {', '.join(major)}.")
    if moderate: reasons.append(f"Moderate drift (0.1 ≤ PSI < 0.25) in: {', '.join(moderate)}.")
    reasons.append(f"Adversarial-validation AUC = {adv_auc:.3f} "
                   + ("(datasets look the same)." if adv_auc < 0.6 else "(a model can tell old and new data apart)."))
    drop = impact["auc_drop"] if impact else 0.0
    gap = 0.0
    if impact:
        t = impact["table"]
        gap = abs(t.loc["Production", "actual_default_rate"] - t.loc["Production", "predicted_default_rate"]) \
            - abs(t.loc["Reference (holdout)", "actual_default_rate"] - t.loc["Reference (holdout)", "predicted_default_rate"])
        reasons.append(f"Model ROC-AUC changed by {-drop:+.3f}; the gap between predicted and actual default "
                       f"rate grew by {gap:+.1%} (concept drift indicator).")
    if drop >= 0.05 or gap >= 0.08 or (major and adv_auc >= 0.7):
        return "RETRAIN", reasons + ["Recommendation: retrain the model on recent data and review the drifted features."]
    if major or moderate or adv_auc >= 0.6 or drop >= 0.02 or gap >= 0.04:
        return "WATCH", reasons + ["Recommendation: monitor closely; investigate the drifted features before the next release."]
    return "OK", reasons + ["Recommendation: no action needed; the model is safe to keep serving."]
