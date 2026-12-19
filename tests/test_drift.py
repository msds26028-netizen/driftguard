"""Automated tests for DriftGuard's drift statistics and verdict logic."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drift import (CAT, NUM, SCENARIOS, adversarial_validation, feature_drift, make_loans,  # noqa: E402
                   model_impact, psi, verdict)

FEATS = NUM + CAT


def run(scenario):
    ref = make_loans(3000, seed=1)
    cur = make_loans(2000, seed=7, **SCENARIOS[scenario])
    d = feature_drift(ref, cur)
    adv = adversarial_validation(ref, cur, FEATS)
    imp = model_impact(ref, cur, FEATS)
    return d, adv, imp, verdict(d, adv["auc"], imp)[0]


def test_psi_zero_for_identical_data():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6


def test_psi_large_for_shifted_data():
    r = np.random.default_rng(0)
    assert psi(r.normal(0, 1, 5000), r.normal(1.5, 1, 5000)) > 0.25


def test_simulated_data_has_expected_columns():
    df = make_loans(500, seed=3)
    assert list(df.columns) == NUM + CAT + ["default"]
    assert df["default"].isin([0, 1]).all()


def test_no_drift_scenario_is_ok():
    d, adv, _, v = run("No drift (healthy)")
    assert v == "OK"
    assert adv["auc"] < 0.6
    assert (d.severity == "Stable").all()


def test_economic_downturn_detects_feature_drift_and_retrains():
    d, adv, _, v = run("Economic downturn")
    major = set(d[d.severity == "Major"].feature)
    assert {"income_k", "credit_score"} <= major
    assert adv["auc"] > 0.7
    assert v == "RETRAIN"


def test_new_market_detects_categorical_drift():
    d, _, _, v = run("New market launch")
    flagged = set(d[d.severity != "Stable"].feature)
    assert {"region", "channel"} <= flagged
    assert v in {"WATCH", "RETRAIN"}


def test_silent_concept_drift_caught_without_feature_drift():
    d, adv, imp, v = run("Silent concept drift")
    assert (d.severity == "Stable").all()          # inputs look unchanged
    assert adv["auc"] < 0.6                        # adversarial validation sees nothing
    t = imp["table"]
    assert t.loc["Production", "actual_default_rate"] > t.loc["Reference (holdout)", "actual_default_rate"] + 0.1
    assert v == "RETRAIN"                          # but the model check still catches it
