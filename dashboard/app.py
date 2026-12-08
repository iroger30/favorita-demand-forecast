"""Favorita replenishment dashboard, built for planners and the Review Board.

Module 5 of the BAN6800 capstone. The audience is non-technical, so every number
on screen is written in units a planner uses and every fairness result is written
against the limit the Review Board agreed in Module 1.

This application presents findings. It does not recommend a course of action.

Run locally:   streamlit run dashboard/app.py
Deploy:        Streamlit Cloud, main file path dashboard/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT.parent / "models"

INK, GREY = "#14242e", "#7b8d97"
GOOD, WARN, BAD = "#0f6b5c", "#b4761a", "#b03a2e"
BAND = "#e3efea"

st.set_page_config(page_title="Favorita replenishment", page_icon="📦", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1180px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .big {font-size: 2.5rem; font-weight: 700; line-height: 1.1; margin-bottom: .1rem;}
  .cap {color: #7b8d97; font-size: .82rem; text-transform: uppercase; letter-spacing: .07em;}
  .sub {color: #4a5f6b; font-size: .92rem;}
  .pass {color: #0f6b5c; font-weight: 700;}
  .fail {color: #b03a2e; font-weight: 700;}
  div[data-testid="stMetricValue"] {font-size: 1.9rem;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- loading
@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    return json.loads((DATA / name).read_text())


@st.cache_data(show_spinner=False)
def load_window() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "test_window.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def load_groups() -> pd.DataFrame:
    return pd.read_csv(DATA / "group_accuracy.csv")


@st.cache_resource(show_spinner=False)
def load_models():
    reg = joblib.load(MODELS / "demand_forecaster.joblib")
    clf = joblib.load(MODELS / "stockout_classifier.joblib")
    return reg, clf


results = load_json("model_results.json")
fair = load_json("fairness_metrics.json")
clf_metrics = load_json("classifier_test_metrics.json")
sens = load_json("sensitivity.json")
shap_top = pd.read_csv(DATA / "shap_global_importance.csv")
win = load_window()
groups = load_groups()

BEST = results["best_regressor"]
LIMIT = fair["thresholds"]["error_parity_mase_gap"]


# ----------------------------------------------------------------- header
st.title("Favorita replenishment forecast")
st.markdown(
    '<p style="color:#4a5f6b;font-size:.95rem">What the forecasting model does, how accurate it is, what drives it, '
    "and how evenly it performs across our store estate. Figures cover the sixteen-day "
    "test window from 12 to 27 January 2017.</p>",
    unsafe_allow_html=True,
)
st.caption(
    "Built on a Favorita-shaped sample, not the live trading data. Every figure must be "
    "regenerated on the real extract before it informs an order."
)

tab_overview, tab_whatif, tab_drivers, tab_fair = st.tabs(
    ["Overview", "Try a forecast", "What drives the forecast", "Fairness and compliance"]
)


# ----------------------------------------------------------------- overview
with tab_overview:
    st.subheader("The problem this addresses")
    st.markdown(
        "Ordering today copies recent sales. It carries no view of promotions, holidays, "
        "paydays or its own uncertainty. Order too much and fresh stock is thrown away. "
        "Order too little and the shelf empties, which costs the sale and sends the next "
        "order lower still. A monthly sales report shows neither failure."
    )

    st.subheader("How accurate it is")
    c1, c2, c3, c4 = st.columns(4)
    improvement = (1 - BEST["MASE"]) * 100
    with c1:
        st.markdown('<p style="color:#7b8d97;font-size:.78rem;text-transform:uppercase;letter-spacing:.07em;margin-bottom:0">Error vs current method</p>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:2.4rem;font-weight:700;line-height:1.1;margin:.1rem 0;color:{GOOD}">{improvement:.0f}% lower</p>', unsafe_allow_html=True)
        st.caption("Target was 10% lower")
    with c2:
        st.markdown('<p style="color:#7b8d97;font-size:.78rem;text-transform:uppercase;letter-spacing:.07em;margin-bottom:0">Typical miss per line per day</p>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:2.4rem;font-weight:700;line-height:1.1;margin:.1rem 0;color:#14242e">{BEST["MAE"]:.1f} units</p>', unsafe_allow_html=True)
        st.caption(f'Current method misses by {BEST["MAE"] / BEST["MASE"]:.1f} units')
    with c3:
        st.markdown('<p style="color:#7b8d97;font-size:.78rem;text-transform:uppercase;letter-spacing:.07em;margin-bottom:0">Day-to-day movement explained</p>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:2.4rem;font-weight:700;line-height:1.1;margin:.1rem 0;color:#14242e">{BEST["R2"] * 100:.0f}%</p>', unsafe_allow_html=True)
        st.caption("Of the variation in daily sales")
    with c4:
        st.markdown('<p style="color:#7b8d97;font-size:.78rem;text-transform:uppercase;letter-spacing:.07em;margin-bottom:0">Store groups within the fairness limit</p>', unsafe_allow_html=True)
        passing = sum(1 for v in fair["regression_error_parity"].values() if v["within_limit"])
        st.markdown(f'<p style="font-size:2.4rem;font-weight:700;line-height:1.1;margin:.1rem 0;color:{BAD}">{passing} of 3</p>', unsafe_allow_html=True)
        st.caption("See the fairness tab")

    st.divider()
    st.subheader("The model in plain language")
    st.markdown(
        "For each store, each product family and each of the next sixteen days, the model "
        "estimates how many units will sell. It learns from four things: what that line sold "
        "on the same weekday in recent weeks, how many items are on promotion, whether the "
        "day is a holiday or a payday, and what kind of store it is.\n\n"
        "It produces a single number, not a range. A planner reviews it and decides the order. "
        "No order is released automatically."
    )

    st.subheader("Forecast against actual, test window")
    sample = win.sample(min(4000, len(win)), random_state=0)
    top = float(np.percentile(np.concatenate([sample.actual, sample.predicted]), 99.5))
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=sample.actual, y=sample.predicted, mode="markers",
        marker=dict(size=4, color=INK, opacity=0.25), name="store-family-day",
        hovertemplate="actual %{x:.0f}<br>forecast %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines",
                             line=dict(color=BAD, dash="dash", width=1.5), name="perfect forecast"))
    fig.update_layout(height=430, xaxis_title="Units actually sold", yaxis_title="Units forecast",
                      xaxis_range=[0, top], yaxis_range=[0, top], plot_bgcolor="white",
                      margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(gridcolor="#eef1f0"); fig.update_yaxes(gridcolor="#eef1f0")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Points on the dashed line are exact. Points above it are over-forecasts, which lead to "
        "waste. Points below are under-forecasts, which empty the shelf. The spread widens as "
        "volume grows, so a single safety-stock rule would not suit both small and large lines."
    )

    st.divider()
    st.subheader("What would knock the forecast off")
    sc = sens["scenarios"]
    labels = {"promotion_plus_10": "Promotion count over-reported by ten",
              "oil_feed_missing": "Oil price feed stops arriving",
              "stale_feed_one_day": "Sales feed arrives a day late",
              "promotion_minus_10": "Promotion count under-reported by ten",
              "roll_mean_plus_10pct": "Recent average overstated by ten per cent"}
    rows = [(labels.get(k, k), v["MASE_delta"]) for k, v in sc.items()]
    rows.sort(key=lambda r: r[1])
    fig2 = go.Figure(go.Bar(
        x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h",
        marker_color=[BAD if r[1] > 0.05 else (WARN if r[1] > 0.01 else GREY) for r in rows],
        text=[f"{r[1]:+.3f}" for r in rows], textposition="outside"))
    fig2.update_layout(height=300, plot_bgcolor="white", xaxis_title="Worsening in forecast error",
                       margin=dict(l=10, r=60, t=10, b=10), showlegend=False)
    fig2.update_xaxes(gridcolor="#eef1f0")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(
        "Both of the two largest risks are data-supply failures rather than modelling choices. "
        "Each costs more accuracy than the gap between the best model tested and the third best."
    )


# ----------------------------------------------------------------- what-if
with tab_whatif:
    st.subheader("Try a forecast")
    st.markdown(
        "Pick a real store and product line from the test window, then change the inputs a "
        "planner controls and watch the forecast move. The actual sales figure is shown so you "
        "can see how close the model came on the day."
    )

    reg, clf = load_models()
    left, right = st.columns([1, 1.45])

    with left:
        store = st.selectbox("Store", sorted(win.store_nbr.unique()), index=0)
        fam_options = sorted(win.loc[win.store_nbr == store, "family"].unique())
        family = st.selectbox("Product family", fam_options, index=0)
        pool = win[(win.store_nbr == store) & (win.family == family)].sort_values("date")
        day = st.selectbox("Date", pool.date.dt.date.tolist(),
                           index=min(len(pool) - 1, len(pool) // 2))
        base = pool[pool.date.dt.date == day].iloc[0]

        st.markdown("**Change the inputs**")
        promo = st.slider("Items on promotion", 0, 60, int(base.onpromotion), 1)
        holiday = st.checkbox("Treat as a holiday", value=bool(base.is_holiday))
        payday = st.checkbox("Treat as a payday", value=bool(base.is_payday))
        recent = st.slider("Recent weekly sales, as a share of normal", 0.5, 1.6,
                           1.0, 0.05,
                           help="Shifts the lag inputs together, to represent a line that has "
                                "been running hotter or colder than usual.")

    row = base.copy()
    row["onpromotion"] = promo
    row["is_holiday"] = int(holiday)
    row["is_payday"] = int(payday)
    for lag in ["lag_16", "lag_17", "lag_23", "lag_30", "roll_mean_28"]:
        row[lag] = float(base[lag]) * recent

    feat_cols = [c for c in reg.feature_names_in_] if hasattr(reg, "feature_names_in_") else None
    X_one = pd.DataFrame([row])[feat_cols] if feat_cols else pd.DataFrame([row]).drop(
        columns=["date", "actual", "predicted", "naive", "error", "risk"], errors="ignore")
    forecast = float(np.clip(reg.predict(X_one)[0], 0, None))
    risk = float(clf.predict_proba(X_one)[0, 1])

    with right:
        a, b, c = st.columns(3)
        a.metric("Forecast", f"{forecast:,.0f} units",
                 delta=f"{forecast - float(base.predicted):+,.0f} vs original inputs")
        b.metric("Actually sold that day", f"{float(base.actual):,.0f} units")
        c.metric("Current method would say", f"{float(base.naive):,.0f} units")

        band = "High" if risk > 0.66 else ("Medium" if risk > 0.33 else "Low")
        st.markdown(
            f"**Stockout risk band: {band}.** This is a rank, not a probability. "
            "A high band means this line sits among the riskier lines today, not that a "
            "stockout is likely. The fairness tab explains why this flag is not fit for use."
        )

        hist = pool.copy()
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=hist.date, y=hist.actual, mode="lines+markers",
                                  name="Actually sold", line=dict(color=INK, width=2)))
        fig3.add_trace(go.Scatter(x=hist.date, y=hist.predicted, mode="lines+markers",
                                  name="Model forecast", line=dict(color=GOOD, width=2, dash="dot")))
        fig3.add_trace(go.Scatter(x=[pd.Timestamp(day)], y=[forecast], mode="markers",
                                  name="Your inputs", marker=dict(color=BAD, size=13, symbol="diamond")))
        fig3.update_layout(height=330, plot_bgcolor="white", yaxis_title="Units",
                           margin=dict(l=10, r=10, t=10, b=10),
                           legend=dict(orientation="h", y=1.14))
        fig3.update_xaxes(gridcolor="#eef1f0"); fig3.update_yaxes(gridcolor="#eef1f0")
        st.plotly_chart(fig3, use_container_width=True)

    st.caption(
        "Promotions are the only input here a planner actually sets. The others describe what "
        "has already happened, so moving them shows how the model behaves rather than offering "
        "an action anyone can take."
    )


# ----------------------------------------------------------------- drivers
with tab_drivers:
    st.subheader("What drives the forecast")
    st.markdown(
        "Each forecast is built from the inputs below. The bars show how much each one moves "
        "the answer on average across the whole test window."
    )

    plain = {
        "dayofweek": "Which day of the week it is",
        "lag_30": "Sales on the same weekday a month ago",
        "lag_23": "Sales on the same weekday three weeks ago",
        "lag_17": "Sales seventeen days ago",
        "lag_16": "Sales sixteen days ago",
        "type_A": "Store format (largest stores)",
        "type_B": "Store format (type B)",
        "type_C": "Store format (type C)",
        "type_D": "Store format (type D)",
        "type_E": "Store format (smallest stores)",
        "dcoilwtico": "National oil price",
        "onpromotion": "Items on promotion",
        "roll_mean_28": "Average of the last four weeks",
        "roll_std_28": "How erratic the line has been",
        "cluster": "Store commercial cluster",
        "is_holiday": "Holiday",
        "is_payday": "Payday",
        "is_weekend": "Weekend",
    }
    top8 = shap_top.head(8).copy()
    namecol = "feature" if "feature" in top8.columns else top8.columns[0]
    valcol = [c for c in top8.columns if c != namecol][0]
    top8["label"] = top8[namecol].map(lambda f: plain.get(f, plain.get(f.split("_")[0], f)))
    top8 = top8.sort_values(valcol)

    fig4 = go.Figure(go.Bar(x=top8[valcol], y=top8["label"], orientation="h",
                            marker_color=INK))
    fig4.update_layout(height=360, plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Average influence on the forecast")
    fig4.update_xaxes(gridcolor="#eef1f0", showticklabels=False)
    st.plotly_chart(fig4, use_container_width=True)

    st.markdown(
        "Three things are worth drawing out. The day of the week matters more than any sales "
        "history, which means the model learned the weekly trading rhythm before it learned "
        "anything about individual lines. Older sales matter more than recent sales, because at "
        "a sixteen-day horizon the freshest usable figure is already stale and noisy, and the "
        "cost is that the forecast is slow to notice a line changing level. And store format "
        "appears high in the list, which means the model uses the kind of store to set the level "
        "of its answer. That is the same attribute it performs unevenly across."
    )

    st.divider()
    st.subheader("Three forecasts explained")
    st.markdown("Picked from the test window: one the model got right, one it over-forecast, one it under-forecast.")

    w = win.dropna(subset=["actual", "predicted"]).copy()
    w["abs_err"] = w.error.abs()
    mid = w[(w.actual > 20) & (w.abs_err < 1)].head(1)
    over = w.sort_values("error", ascending=False).head(1)
    under = w.sort_values("error").head(1)
    cases = [("Close to the mark", mid), ("Over-forecast", over), ("Under-forecast", under)]
    cols = st.columns(3)
    for (title, case), col in zip(cases, cols):
        if case.empty:
            continue
        r = case.iloc[0]
        with col:
            st.markdown(f"**{title}**")
            st.markdown(
                f"Store {int(r.store_nbr)}, {str(r.family).title()}, "
                f"{pd.Timestamp(r.date).strftime('%d %B')}"
            )
            st.markdown(
                f"Forecast **{r.predicted:,.0f}** units, sold **{r.actual:,.0f}**."
            )
            if title == "Close to the mark":
                st.caption(
                    "A steady line on an ordinary trading day. Recent weekday sales and the day "
                    "of the week agreed with each other, and nothing unusual pulled the answer away."
                )
            elif title == "Over-forecast":
                st.caption(
                    "Recent weeks looked healthy, so the model expected a normal day. Sales came "
                    "in far below. Where the actual figure is zero, the likeliest explanation is "
                    "an empty shelf rather than absent demand, and our data cannot tell the two "
                    "apart."
                )
            else:
                st.caption(
                    "The line sold far more than its recent history suggested. The model has no "
                    "input that would have warned it, which is the kind of day a planner's local "
                    "knowledge still beats the forecast."
                )


# ----------------------------------------------------------------- fairness
with tab_fair:
    st.subheader("Fairness and compliance")
    st.markdown(
        "In Module 1 the Review Board agreed a limit before any model was built: the forecast "
        "must not serve one kind of store materially worse than another. The gap between the "
        f"best-served and worst-served group must stay at or below **{LIMIT:.2f}**. "
        "The results below are measured against that limit."
    )

    cols = st.columns(3)
    names = {"type": "Store format", "cluster": "Commercial cluster", "city": "City"}
    for (attr, block), col in zip(fair["regression_error_parity"].items(), cols):
        ok = block["within_limit"]
        with col:
            st.markdown(f'<p style="color:#7b8d97;font-size:.78rem;text-transform:uppercase;letter-spacing:.07em;margin-bottom:0">{names.get(attr, attr)}</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p style="font-size:2.4rem;font-weight:700;line-height:1.1;margin:.1rem 0;color:{GOOD if ok else BAD}">{block["mase_gap"]:.3f}</p>',
                unsafe_allow_html=True)
            st.markdown(
                f'<span style="color:{GOOD if ok else BAD};font-weight:700">{"Within limit" if ok else "Over the limit"}</span>'
                f'<span style="color:#4a5f6b;font-size:.9rem"> &nbsp;·&nbsp; range {block["gap_ci_low"]:.3f} to {block["gap_ci_high"]:.3f}</span>',
                unsafe_allow_html=True)
            st.caption(f"Worst served: {block['worst_group']}. Best served: {block['best_group']}.")

    st.markdown(
        "The range beside each figure is the margin of error. In all three cases the whole range "
        "sits above the limit, so these gaps are real rather than an accident of a small sample."
    )

    st.divider()
    st.subheader("Where the metric changes the answer")
    gt = groups[groups.attribute == "type"].sort_values("group")
    fig5 = go.Figure()
    fig5.add_trace(go.Bar(x=gt.group, y=gt.MAE, name="Average miss, in units",
                          marker_color=GREY, yaxis="y"))
    fig5.add_trace(go.Scatter(x=gt.group, y=gt.MASE, name="Miss compared with each group's own baseline",
                              mode="lines+markers", line=dict(color=BAD, width=3), yaxis="y2"))
    fig5.update_layout(
        height=380, plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Store format, A largest to E smallest",
        yaxis=dict(title="Units", gridcolor="#eef1f0"),
        yaxis2=dict(title="Scaled error", overlaying="y", side="right", range=[0, 0.7]),
        legend=dict(orientation="h", y=1.14))
    st.plotly_chart(fig5, use_container_width=True)
    st.markdown(
        "Read the grey bars alone and the model looks kindest to the smallest stores, because it "
        "misses by two units there against seven in the largest. The red line scales each group's "
        "error against what that group could achieve with no model at all, and the ranking turns "
        "over. The smallest stores are the ones the model helps least. A review that reported only "
        "the grey bars would have found no problem."
    )

    st.divider()
    st.subheader("The stockout flag")
    c = fair["classification_fairness"]["type"]
    bg = pd.DataFrame(c["by_group"]).sort_values("group")
    m1, m2, m3 = st.columns(3)
    m1.metric("Correct when it raises an alarm", f"{clf_metrics['precision'] * 100:.0f}%",
              help="Out of every hundred alarms, this many are real.")
    m2.metric("Real stockouts it catches", f"{clf_metrics['recall'] * 100:.0f}%")
    m3.metric("False alarms per real one", f"{clf_metrics['fp'] / max(clf_metrics['tp'], 1):.0f}")

    fig6 = go.Figure(go.Bar(
        x=bg.group.astype(str), y=bg.selection_rate,
        marker_color=[BAD if v > 0.5 else INK for v in bg.selection_rate],
        text=[f"{v:.1%}" for v in bg.selection_rate], textposition="outside"))
    fig6.add_hline(y=0.0412, line_dash="dash", line_color=GREY,
                   annotation_text="Days that were genuinely stockouts, 4.1%",
                   annotation_position="top left")
    fig6.update_layout(height=340, plot_bgcolor="white", yaxis_tickformat=".0%",
                       yaxis_range=[0, 1.18], xaxis_title="Store format",
                       yaxis_title="Share of days flagged", margin=dict(l=10, r=10, t=30, b=10))
    fig6.update_yaxes(gridcolor="#eef1f0")
    st.plotly_chart(fig6, use_container_width=True)
    st.markdown(
        "The flag raises an alarm on every single day in the two smallest store formats, and on "
        "roughly one day in a thousand in format C, where it has never once caught a real "
        "stockout. It has not learned to spot a stockout. It has learned that small stores run "
        "out more often, which was already recorded in the data quality review, and turned that "
        "into a rule. A store that is warned every day receives no information, and a store that "
        "is never warned receives none either."
    )

    with st.expander("What was tried to correct it, and what it cost"):
        mit = fair["mitigation"]
        tbl = pd.DataFrame({
            "Measure": ["Gap in warning rates between formats", "Gap in flagging rates between formats",
                        "Real stockouts caught", "Overall usefulness score"],
            "Before": [f"{mit['before']['equalized_odds_difference']:.3f}",
                       f"{mit['before']['demographic_parity_difference']:.3f}",
                       f"{mit['before']['recall']:.3f}", f"{mit['before']['f1']:.3f}"],
            "After correction": [f"{mit['after']['equalized_odds_difference']:.3f}",
                                 f"{mit['after']['demographic_parity_difference']:.3f}",
                                 f"{mit['after']['recall']:.3f}", f"{mit['after']['f1']:.3f}"],
        })
        st.table(tbl)
        st.markdown(
            "A group-specific threshold removes most of the inequality and halves the flag's "
            "usefulness in doing so. An alarm that is evenly distributed and still wrong nine "
            "times in ten is fairer and no more useful."
        )

    st.divider()
    st.subheader("What the model can and cannot do")
    can, cannot = st.columns(2)
    with can:
        st.markdown("**It can**")
        st.markdown(
            "- Estimate units for a store, a product family and a day, sixteen days ahead\n"
            "- Beat the current ordering rule by a wide margin on average\n"
            "- Show which inputs moved any individual forecast\n"
            "- Report its own accuracy separately for each kind of store"
        )
    with cannot:
        st.markdown("**It cannot**")
        st.markdown(
            "- Give a range around its answer, so it carries no visible uncertainty\n"
            "- Tell demand apart from a stockout, because the data records only what sold\n"
            "- Serve all store formats equally, which is measured above\n"
            "- Justify an order on its own. A planner reviews every one"
        )

    st.info(
        "**Transparency statement.** This model holds no customer data. No shopper, age, gender "
        "or ethnicity appears anywhere in it. Fairness here is measured across stores and the "
        "communities they serve, because that is the level at which this system can help or harm "
        "people. Both models are recorded in the model registry as candidates and are marked as "
        "blocked from release against the Module 1 fairness limit. Accuracy figures come from a "
        "Favorita-shaped sample and must be regenerated on live data before any order is placed."
    )

st.divider()
st.caption(
    "BAN6800 Business Analytics Capstone, Module 5 · Roger Ikuzwe, Nexford University · "
    "Model and fairness results from Module 4 · Data pipeline from Module 3 · "
    "Goals and ethical commitments from Module 1"
)
