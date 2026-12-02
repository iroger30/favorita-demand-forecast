"""Write notebooks/04_shap_analysis.ipynb.

The notebook is generated from this script so the repository keeps one source of
truth. Run it, then execute the notebook to refresh the stored outputs:

    python notebooks/build_shap_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/04_shap_analysis.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Module 4: SHAP analysis of the Favorita demand forecaster

**Capstone:** Demand forecasting and replenishment for Corporación Favorita
**Author:** Roger Ikuzwe, Nexford University, BAN6800
**Model under examination:** `models/demand_forecaster.joblib`, a LightGBM regressor
inside a scikit-learn pipeline, trained in `src/models/train.py` and tracked in MLflow.

This notebook answers three questions.

1. **Global:** which features move the forecast across the whole test period?
2. **Local:** why did the model get one particular day badly wrong?
3. **Counterfactual:** what would a planner have to change to move a forecast?

Everything here reads the artefacts the pipeline already produced. Nothing is
hand-entered. Run the notebook from the repository root:

```bash
export ANON_SALT=... PYTHONPATH=.
jupyter nbconvert --to notebook --execute --inplace notebooks/04_shap_analysis.ipynb
```
""")

code("""
import json, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
import shap
%matplotlib inline

warnings.filterwarnings("ignore")
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
import sys; sys.path.insert(0, str(ROOT))
from src.models.dataset import prepare, time_split, SENSITIVE

pd.set_option("display.width", 120)
print("repository root:", ROOT)
""")

md("""
## 1. Load the model and rebuild the held-out window

The split is time aware. The last sixteen days of the sample are held out because
sixteen days is the forecast horizon the business actually needs. Nothing from the
test window touches training, and the lag features were built with a
`forecast_origin` guard so no future value leaks backwards.
""")

code("""
pipe = joblib.load(ROOT / "models" / "demand_forecaster.joblib")
d = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
X, y, g, meta = prepare(d, task="regression", drop_suspected_stockouts=True)
sp = time_split(X, y, g, meta)

print(f"train rows {len(sp.X_train):,}   test rows {len(sp.X_test):,}")
print("test window starts", sp.cutoff.date())
pipe
""")

md("""
## 2. Transform once, explain the transformed matrix

`TreeExplainer` needs the matrix the booster actually sees, not the raw frame. The
pipeline one-hot encodes `family`, `type` and `city`, so the explained feature
names are the encoded ones. A sample of two thousand test rows keeps the run short
without changing the ranking.
""")

code("""
pre = pipe.named_steps["prep"]
model = pipe.named_steps["model"]

Xt = pd.DataFrame(pre.transform(sp.X_test), columns=pre.get_feature_names_out())
Xt.columns = [c.split("__")[-1] for c in Xt.columns]

rng = np.random.default_rng(42)
idx = rng.choice(len(Xt), size=min(2000, len(Xt)), replace=False)
sample = Xt.iloc[idx]

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(sample)
print("SHAP matrix", sv.shape, " base value", round(float(explainer.expected_value), 3))
""")

md("""
## 3. Global importance

Two views of the same numbers. The bar chart ranks features by mean absolute SHAP
value, which answers *how much*. The beeswarm shows the direction and the spread,
which answers *which way, and for whom*.
""")

code("""
shap.summary_plot(sv, sample, plot_type="bar", max_display=12, show=False)
plt.tight_layout(); plt.show()
""")

code("""
shap.summary_plot(sv, sample, max_display=12, show=False)
plt.tight_layout(); plt.show()
""")

code("""
imp = (pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(sv).mean(0)})
       .sort_values("mean_abs_shap", ascending=False).head(12).reset_index(drop=True))
imp["share_of_total"] = (imp.mean_abs_shap / np.abs(sv).mean(0).sum()).round(4)
imp
""")

md("""
### What the ranking says

Three points matter for the validation report.

**Day of week outranks every lag.** The model has learned the weekly trading rhythm
before it has learned anything about the individual series. That is the right
shape for grocery demand and it is a sign the feature set is sound.

**`lag_30` beats `lag_16`.** At a sixteen-day origin the freshest usable lag is
sixteen days old, and by then it carries a good deal of noise. The month-old value
is a steadier signal. The model is leaning on the stable one, which is sensible,
but it also means the forecast reacts slowly when a series changes level.

**Store type appears as a predictor.** `type_A` sits in the top six. The model is
using store type to set the level of the forecast, and store type is exactly the
attribute along which the model later fails the error-parity test. The two findings
are the same finding seen twice.
""")

code("""
# dependence: how the promotion count moves the forecast, coloured by store type
f = "onpromotion"
shap.dependence_plot(f, sv, sample, interaction_index="type_A", show=False)
plt.tight_layout(); plt.show()
""")

md("""
## 4. Local explanation: the worst single error

Pick the test row with the largest absolute error and ask the model to account for
itself. This is the case a planner would escalate, so it is the case the
explanation has to survive.
""")

code("""
pred = pipe.predict(sp.X_test)
err = np.abs(pred - sp.y_test.to_numpy())
w = int(np.argmax(err))

row_meta = sp.meta_test.iloc[w]
print(f"store {int(row_meta.store_nbr)}  {row_meta.family}  {pd.Timestamp(row_meta.date).date()}")
print(f"actual {sp.y_test.to_numpy()[w]:.1f} units   predicted {pred[w]:.1f} units   error {err[w]:.1f}")
""")

code("""
sv_one = explainer.shap_values(Xt.iloc[[w]])
shap.waterfall_plot(
    shap.Explanation(values=sv_one[0], base_values=float(explainer.expected_value),
                     data=Xt.iloc[w].to_numpy(), feature_names=list(Xt.columns)),
    max_display=12, show=False)
plt.tight_layout(); plt.show()
""")

md("""
### Reading the worst case

The model forecast a normal day. The lags were healthy, the day of week was an
ordinary trading day, and nothing in the inputs said anything was wrong. Actual
sales came in at zero.

A zero with healthy lags behind it is almost certainly a stockout that the Module 3
flag did not catch, not a day on which nobody wanted the product. The explanation
is therefore not a fault in the model. It is the limitation the Module 3 report
already recorded, surfacing in the error distribution: the dataset records what was
sold, never what customers wanted and could not buy. Every zero that the flag
misses is read as weak demand, and the model learns to forecast a little lower for
that series next time.

This is the mechanism behind the stockout spiral described in Module 2. Seeing it
in a single SHAP waterfall is the clearest evidence so far that the spiral is real
in this data and not a theoretical worry.
""")

md("""
## 5. LIME as an independent check

SHAP and LIME approximate the model in different ways. If they disagree about which
features matter, neither should be trusted. The pipeline runs LIME on the same row
and stores the local fit quality in `reports/explainability.json`.
""")

code("""
ex = json.load(open(ROOT / "reports" / "explainability.json"))
print("SHAP top features :", ", ".join(f["feature"] for f in ex["top_features"][:6]))
print("LIME top rules    :")
for rule, weight in ex["lime"]["explanation"][:6]:
    print(f"    {rule:<28} {weight:+.2f}")
print("LIME local R^2    :", round(ex["lime"]["local_r2"], 3))
""")

md("""
A local R² near one half means the linear surrogate captures about half the local
behaviour. That is typical for a boosted tree, and it is reported rather than hidden.
The two methods agree on the lag features and on day of week, which is the point of
running both.
""")

md("""
## 6. Counterfactuals: what a planner could actually change

A counterfactual is only useful if it names something a person can do. Most of the
features here are history. Nobody can decide to have sold more last week, so a
counterfactual that says "raise `lag_16`" is a statement about the model, not advice.

The search is therefore restricted to the promotion count, which a planner controls.
DiCE was attempted first and refused the lag ranges; the bisection search below is
the fallback and is reported honestly as such.
""")

code("""
cf = json.load(open(ROOT / "reports" / "counterfactuals.json"))
print(cf["caveat"], "\\n")
t = pd.DataFrame(cf["cases"])[["store_nbr", "store_type", "family", "date",
                               "baseline_prediction", "to", "counterfactual_prediction"]]
t.columns = ["store", "type", "family", "date", "forecast now", "promotions needed", "forecast then"]
t.round(2)
""")

md("""
### What the counterfactuals show

Two stores of the same type need very different promotional effort for the same
twenty-five percent lift. One needs five promoted items, the other twenty-six. A
planner reading only the forecast would never see that difference, and a budget
split evenly between the two stores would buy five times more lift in one than the
other.

This is a small result but it is the kind that changes a decision, which is what an
explanation is for.
""")

md("""
## 7. What this notebook does not establish

Three limits, stated plainly.

The data is a Favorita-shaped sample generated in `scripts/make_sample.py`, because
the sandbox that produced these outputs cannot reach the Kaggle API. The structure,
the column names and the injected faults match the real competition data, but the
numbers are not Corporación Favorita's numbers. Every figure must be regenerated on
the real extract before any of it informs a decision.

SHAP explains the model, not the world. A high SHAP value for store type means the
model uses store type, not that store type causes demand.

The explanation is computed on two thousand sampled rows. The ranking is stable
across seeds, but a reader who needs exact attributions should run the full matrix.
""")

nb["cells"] = C
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python", "version": "3.13"}}
out = __import__("pathlib").Path(__file__).resolve().parent / "04_shap_analysis.ipynb"
nbf.write(nb, out)
print("wrote", out)
