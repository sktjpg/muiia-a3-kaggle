import importlib
import json
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import FIGS, OUT, ChurnFeatures, load, outer_cv, xy

warnings.filterwarnings("ignore")
tuning = importlib.import_module("05_tuning")


def registry():
    best = json.loads((OUT / "lgbm_best_params.json").read_text())
    threshold = best.pop("threshold")
    params = {k.replace("clf__", ""): v for k, v in best.items()}
    return {
        "lgbm_tuned": tuning.tuned(tuning.lgbm_pipe(**params)),
        "lgbm_default": tuning.tuned(tuning.lgbm_pipe()),
        "lr_full_median": tuning.tuned(Pipeline([("fe", ChurnFeatures(impute="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))])),
        "vote_rl_lgbm_rf": tuning.candidates()["Votación suave RL + LGBM + RF"],
        "vote_lgbm_xgb_rf": tuning.candidates()["Votación suave LGBM + XGB + RF"],
    }, threshold


def oof(model, X, y):
    cv = outer_cv(repeats=1)
    proba = np.zeros(len(y))
    pred = np.zeros(len(y), dtype=int)
    thresholds = []
    for tr, te in cv.split(X, y):
        est = clone(model).fit(X.iloc[tr], y[tr])
        proba[te] = est.predict_proba(X.iloc[te])[:, 1]
        pred[te] = est.predict(X.iloc[te])
        thresholds.append(est.best_threshold_)
    return proba, pred, thresholds


def figure(proba, pred, y, threshold, name):
    prec, rec, thr = precision_recall_curve(y, proba)
    grid = np.linspace(0.05, 0.8, 76)
    f1s = [f1_score(y, (proba >= t).astype(int)) for t in grid]
    cm = confusion_matrix(y, pred)
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
    axes[0].plot(grid, f1s, color="#c0392b")
    axes[0].axvline(threshold, color="grey", ls="--", lw=0.8)
    axes[0].axvline(0.5, color="#2c7fb8", ls=":", lw=0.8)
    axes[0].set_xlabel("umbral", fontsize=8)
    axes[0].set_ylabel("F1 (fuera de pliegue)", fontsize=8)
    axes[0].set_title("F1 según el umbral", fontsize=9)
    axes[1].plot(rec, prec, color="#2c7fb8")
    axes[1].set_xlabel("recall", fontsize=8)
    axes[1].set_ylabel("precisión", fontsize=8)
    axes[1].set_title("Curva precisión-recall", fontsize=9)
    axes[2].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        axes[2].text(j, i, str(v), ha="center", va="center", fontsize=10, color="white" if v > cm.max() / 2 else "black")
    axes[2].set_xticks([0, 1], ["pred. 0", "pred. 1"], fontsize=8)
    axes[2].set_yticks([0, 1], ["real 0", "real 1"], fontsize=8)
    axes[2].set_title("Matriz de confusión (fuera de pliegue)", fontsize=9)
    for ax in axes[:2]:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / f"fig5_final_{name}.png", dpi=170)
    plt.close(fig)
    return cm


def main():
    name = sys.argv[1]
    out_name = sys.argv[2] if len(sys.argv) > 2 else "submission_final.csv"
    train, test = load()
    X, y = xy(train)
    models, _ = registry()
    model = models[name]
    proba, pred, thresholds = oof(model, X, y)
    cm = figure(proba, pred, y, float(np.mean(thresholds)), name)
    final = clone(model).fit(X, y)
    Xt = test.drop(columns=["CustomerId", "Surname"])
    labels = final.predict(Xt)
    sub = pd.DataFrame({"CustomerId": test["CustomerId"], "Exited": labels.astype(int)})
    sub.to_csv(OUT / out_name, index=False)
    report = {
        "model": name,
        "oof_f1": round(f1_score(y, pred), 4),
        "oof_f1_at_0.5": round(f1_score(y, (proba >= 0.5).astype(int)), 4),
        "oof_f1_at_0.25_0.45": [round(f1_score(y, (proba >= t).astype(int)), 4) for t in (0.25, 0.35, 0.45)],
        "oof_thresholds": [round(t, 3) for t in thresholds],
        "confusion": cm.tolist(),
        "final_threshold": round(float(final.best_threshold_), 3),
        "test_positive_rate": round(float(labels.mean()), 4),
        "train_positive_rate": round(float(y.mean()), 4),
    }
    pd.DataFrame({"CustomerId": train["CustomerId"], "Exited": y, "oof_proba": proba.round(5), "oof_pred": pred}).to_csv(OUT / f"oof_{name}.csv", index=False)
    (OUT / f"final_{name}.json").write_text(json.dumps(report, indent=1))
    print(report)


if __name__ == "__main__":
    main()
