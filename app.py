"""DriftGuard - ML data-drift and model-monitoring dashboard (Streamlit)."""
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from drift import (CAT, NUM, SCENARIOS, TARGET, adversarial_validation, feature_drift, make_loans,
                   model_impact, verdict)

st.set_page_config(page_title="DriftGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ DriftGuard: ML Model Monitoring")
st.caption("A deployed model is trained on old data. DriftGuard checks whether new production data has drifted, "
           "whether the model can still be trusted, and when to retrain. Built by Junaid Shabir (MSDS26028), ITU.")

with st.sidebar:
    st.header("Production scenario")
    preset = st.selectbox("Preset", list(SCENARIOS))
    p = {"income_shift": 0.0, "credit_shift": 0.0, "new_region_share": 0.0, "online_share": 0.3,
         "concept_shift": 0.0, **SCENARIOS[preset]}
    st.caption("Or tune the drift yourself:")
    income = st.slider("Income change (%)", -50, 50, int(p["income_shift"] * 100), 5)
    credit = st.slider("Credit-score shift (points)", -100, 100, int(p["credit_shift"]), 5)
    region = st.slider("New region (Quetta) share", 0.0, 0.6, float(p["new_region_share"]), 0.05)
    online = st.slider("Online applications share", 0.0, 1.0, float(p["online_share"]), 0.05)
    concept = st.slider("Concept drift (default risk change)", 0.0, 1.5, float(p["concept_shift"]), 0.1)
    n = st.select_slider("Production batch size", [500, 1000, 2000, 3000], 2000)


@st.cache_data
def data(income, credit, region, online, concept, n):
    ref = make_loans(3000, seed=1)
    cur = make_loans(n, seed=7, income_shift=income / 100, credit_shift=credit, new_region_share=region,
                     online_share=online, concept_shift=concept)
    return ref, cur


@st.cache_data
def analyse(income, credit, region, online, concept, n):
    ref, cur = data(income, credit, region, online, concept, n)
    feats = NUM + CAT
    d = feature_drift(ref, cur)
    adv = adversarial_validation(ref, cur, feats)
    imp = model_impact(ref, cur, feats)
    return d, adv, imp


args = (income, credit, region, online, concept, n)
ref, cur = data(*args)
with st.spinner("Running drift tests, adversarial validation and model evaluation..."):
    d, adv, imp = analyse(*args)
v, reasons = verdict(d, adv["auc"], imp)

color = {"OK": "green", "WATCH": "orange", "RETRAIN": "red"}[v]
st.markdown(f"## Verdict: :{color}[{v}]")
t = imp["table"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Drifted features", int((d.severity != "Stable").sum()), f"of {len(d)}", delta_color="off")
c2.metric("Adversarial AUC", f"{adv['auc']:.3f}", "0.5 = no drift", delta_color="off")
c3.metric("Model ROC-AUC (production)", f"{t.loc['Production', 'roc_auc']:.3f}",
          f"{-imp['auc_drop']:+.3f} vs training")
c4.metric("Actual default rate", f"{t.loc['Production', 'actual_default_rate']:.1%}",
          f"{t.loc['Production', 'actual_default_rate'] - t.loc['Reference (holdout)', 'actual_default_rate']:+.1%}")
for r in reasons:
    st.write("• " + r)

tab1, tab2, tab3, tab4 = st.tabs(["📊 Feature drift", "🔍 Compare distributions", "🤖 Adversarial validation",
                                  "📉 Model impact"])
with tab1:
    st.write("**PSI** (Population Stability Index): < 0.1 stable, 0.1-0.25 moderate, ≥ 0.25 major. "
             "**KS test** for numeric and **chi-square** for categorical features (p < 0.05 = significant change).")
    fig = px.bar(d, x="feature", y="psi", color="severity",
                 color_discrete_map={"Stable": "#2f9e44", "Moderate": "#f59f00", "Major": "#e03131"})
    fig.add_hline(y=0.1, line_dash="dot"); fig.add_hline(y=0.25, line_dash="dash")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(d.round(4), use_container_width=True)
with tab2:
    f = st.selectbox("Feature", NUM + CAT)
    if f in NUM:
        g = go.Figure([go.Histogram(x=ref[f], name="Training (reference)", opacity=0.6, histnorm="probability"),
                       go.Histogram(x=cur[f], name="Production", opacity=0.6, histnorm="probability")])
        g.update_layout(barmode="overlay")
    else:
        a = ref[f].value_counts(normalize=True).rename("Training (reference)")
        b = cur[f].value_counts(normalize=True).rename("Production")
        g = px.bar(pd.concat([a, b], axis=1).fillna(0), barmode="group")
    st.plotly_chart(g, use_container_width=True)
with tab3:
    st.write("A Random Forest is trained to tell **training rows** from **production rows** (3-fold CV). "
             "If it cannot (AUC ≈ 0.5), the data has not changed. The features it relies on are the ones that drifted most.")
    st.plotly_chart(px.bar(adv["importance"], x="importance", y="feature", orientation="h")
                    .update_yaxes(autorange="reversed"), use_container_width=True)
with tab4:
    st.write("The model is trained on reference data, then scored on a reference holdout and on production. "
             "**Concept drift** can lower performance even when the inputs look unchanged; try the "
             "'Silent concept drift' preset.")
    st.dataframe(t.round(3), use_container_width=True)
    m = t[["accuracy", "macro_f1", "roc_auc"]].reset_index().melt(id_vars="index")
    st.plotly_chart(px.bar(m, x="variable", y="value", color="index", barmode="group",
                           labels={"variable": "metric", "index": "data"}), use_container_width=True)
