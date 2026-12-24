"""Fit the notebook's logistic regression and export it for the browser demo.

Run from the repository root: python demo/export.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

HERE = Path(__file__).parent
nb = json.loads(next(HERE.parent.glob("*.ipynb")).read_text(encoding="utf-8"))["cells"]
env = {}
for i in (5, 7, 14, 16, 18, 42):              # imports, IBM data, cleaning, features, split
    exec("".join(nb[i]["source"]), env)
model = env["LogisticRegression"](max_iter=1000, random_state=42).fit(env["X_train_sc"], env["y_train"])
proba = model.predict_proba(env["X_test_sc"])[:, 1]
df = env["df"]
rate = lambda col: {str(k): [round(float(v), 4), int(n)] for k, v, n in
                    df.groupby(col)["Attrition_Binary"].agg(["mean", "size"]).itertuples()}
data = {
    "features": env["feature_cols"], "mean": env["scaler"].mean_.tolist(), "scale": env["scaler"].scale_.tolist(),
    "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
    "auc": float(env["roc_auc_score"](env["y_test"], proba)),
    "test": sorted([[round(float(p), 5), int(y)] for p, y in zip(proba, env["y_test"])], reverse=True),
    "median": {c: float(df[c].median()) for c in env["feature_cols"]},
    "rates": {c: rate(c) for c in ("OverTime", "JobRole", "Department", "BusinessTravel", "JobLevel")},
    "check": {"x": env["X_test"].iloc[:12].values.tolist(), "p": proba[:12].tolist()},
}
(HERE / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
print(data["auc"], len(data["test"]))
