import sys
import warnings
from functools import partial

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import SelectKBest, SequentialFeatureSelector, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import N_JOBS, OUT, SEED, ChurnFeatures, evaluate, load, outer_cv, save_table, summarise, tuned, xy

warnings.filterwarnings("ignore")
LOW_VALUE = ["CreditScore", "HasCrCard", "Tenure", "EstimatedSalary", "TenureByAge", "BalanceSalaryLog",
             "CreditScore_missing", "HasCrCard_missing", "EstimatedSalary_missing"]


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X.columns])


def lgbm():
    return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, verbose=-1)


def lr(**kw):
    return LogisticRegression(max_iter=3000, **kw)


def variants():
    mi = partial(mutual_info_classif, random_state=SEED)
    out = {}
    for k in (6, 10, 15, 20):
        out[f"RL | filtro MI k={k}"] = tuned(Pipeline([("fe", ChurnFeatures()), ("sc", StandardScaler()), ("sel", SelectKBest(mi, k=k)), ("clf", lr())]))
    for c in (0.01, 0.05):
        out[f"RL | L1 (C={c})"] = tuned(Pipeline([("fe", ChurnFeatures()), ("sc", StandardScaler()), ("clf", lr(penalty="l1", solver="liblinear", C=c))]))
    out["RL | envolvente SFS forward"] = tuned(Pipeline([("fe", ChurnFeatures()), ("sc", StandardScaler()),
        ("sel", SequentialFeatureSelector(lr(), direction="forward", n_features_to_select="auto", tol=1e-3, scoring="roc_auc", cv=3)), ("clf", lr())]))
    out["LGBM | todas"] = tuned(Pipeline([("fe", ChurnFeatures(impute="none")), ("clf", lgbm())]))
    out["LGBM | sin variables de poco valor"] = tuned(Pipeline([("fe", ChurnFeatures(impute="none")), ("drop", DropColumns(tuple(LOW_VALUE))), ("clf", lgbm())]))
    return out


def importance_report(X, y):
    rows = []
    fe = ChurnFeatures(impute="none")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        f = clone(fe).fit(X.iloc[tr], y[tr])
        xtr, xte = f.transform(X.iloc[tr]), f.transform(X.iloc[te])
        model = lgbm().fit(xtr, y[tr])
        res = permutation_importance(model, xte, y[te], scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
        rows.append(pd.Series(res.importances_mean, index=xte.columns, name=fold))
    imp = pd.concat(rows, axis=1)
    frame = pd.DataFrame({"variable": imp.index, "perm_AUC_media": imp.mean(axis=1).round(4), "perm_AUC_sd": imp.std(axis=1).round(4)})
    frame = frame.sort_values("perm_AUC_media", ascending=False)
    save_table(frame, "perm_importance")

    full = ChurnFeatures().fit(X, y)
    xs = StandardScaler().fit_transform(full.transform(X))
    names = full.transform(X.head()).columns
    sfs = SequentialFeatureSelector(lr(), direction="forward", n_features_to_select="auto", tol=1e-3, scoring="roc_auc", cv=3).fit(xs, y)
    sel = SelectKBest(partial(mutual_info_classif, random_state=SEED), k=10).fit(xs, y)
    l1 = lr(penalty="l1", solver="liblinear", C=0.01).fit(xs, y)
    lines = [
        "SFS forward (todo train, solo descriptivo): " + ", ".join(names[sfs.get_support()]),
        "MI top10 (todo train, solo descriptivo): " + ", ".join(names[sel.get_support()]),
        "L1 C=0.01 coef != 0: " + ", ".join(f"{n}={c:+.2f}" for n, c in zip(names, l1.coef_[0]) if abs(c) > 1e-9),
    ]
    (OUT / "selection_descriptive.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(frame.to_string(index=False))


def main():
    train, _ = load()
    X, y = xy(train)
    if "importance" in sys.argv:
        importance_report(X, y)
        return
    cv = outer_cv(repeats=3)
    frames = []
    for name, model in variants().items():
        folds = evaluate(name, model, X, y, cv if "SFS" not in name else outer_cv(repeats=1))
        frames.append(folds)
        print(summarise(folds).to_string(index=False, header=False), flush=True)
    allf = pd.concat(frames)
    allf.to_csv("../out/selection_folds.csv", index=False)
    save_table(summarise(allf), "selection_summary")


if __name__ == "__main__":
    main()
