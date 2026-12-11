import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out"
FIGS = ROOT / "figs"
SEED = 42
N_JOBS = 4
TARGET = "Exited"
ID_COLS = ["CustomerId", "Surname"]
RAW_NUM = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
RAW_BIN = ["HasCrCard", "IsActiveMember"]
RAW_CAT = ["Geography", "Gender"]
PRODUCTS = "NumOfProducts"
MISSING_COLS = ["CreditScore", "Balance", "NumOfProducts", "HasCrCard", "EstimatedSalary"]


def load():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    return train, test


def xy(train):
    return train.drop(columns=ID_COLS + [TARGET]), train[TARGET].to_numpy()


def outer_cv(repeats=3):
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)


def inner_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1)


class ChurnFeatures(BaseEstimator, TransformerMixin):

    def __init__(self, impute="iterative", indicators=True, engineered=True, products_onehot=True):
        self.impute = impute
        self.indicators = indicators
        self.engineered = engineered
        self.products_onehot = products_onehot

    def fit(self, X, y=None):
        base = self._encode(X)
        self.num_cols_ = list(base.columns)
        if self.impute == "iterative":
            self.imputer_ = IterativeImputer(max_iter=10, random_state=SEED, sample_posterior=False)
        elif self.impute == "median":
            self.imputer_ = SimpleImputer(strategy="median")
        else:
            self.imputer_ = None
        if self.imputer_ is not None:
            self.imputer_.fit(base)
        self.products_mode_ = float(np.nanmedian(base[PRODUCTS]))
        return self

    def transform(self, X):
        base = self._encode(X)
        if self.imputer_ is None:
            filled = base.copy()
        else:
            filled = pd.DataFrame(self.imputer_.transform(base), columns=self.num_cols_, index=X.index)
            filled[PRODUCTS] = np.clip(np.rint(filled[PRODUCTS]), 1, 4)
            filled["HasCrCard"] = np.clip(np.rint(filled["HasCrCard"]), 0, 1)
            filled["Balance"] = filled["Balance"].clip(lower=0)
        out = filled.copy()
        if self.indicators:
            for col in MISSING_COLS:
                out[f"{col}_missing"] = X[col].isna().astype(float).to_numpy()
        if self.products_onehot:
            for k in (1, 2, 3):
                out[f"Products_{k}"] = (filled[PRODUCTS] == k).astype(float)
            out["Products_4"] = (filled[PRODUCTS] >= 4).astype(float)
        if self.engineered:
            out["BalanceZero"] = (filled["Balance"] <= 0).astype(float).where(filled["Balance"].notna())
            out["AgeSq"] = (filled["Age"] - 40.0) ** 2 / 100.0
            out["ActiveXAge"] = filled["IsActiveMember"] * filled["Age"]
            out["GermanyXAge"] = out["Geo_Germany"] * filled["Age"]
            out["BalanceSalaryLog"] = np.log1p(filled["Balance"]) - np.log1p(filled["EstimatedSalary"])
            out["TenureByAge"] = filled["Tenure"] / filled["Age"]
            out["InactiveOld"] = ((filled["IsActiveMember"] == 0) & (filled["Age"] >= 45)).astype(float)
        return out

    def _encode(self, X):
        frame = X[RAW_NUM + RAW_BIN + [PRODUCTS]].astype(float).copy()
        frame["Geo_Germany"] = (X["Geography"] == "Germany").astype(float)
        frame["Geo_Spain"] = (X["Geography"] == "Spain").astype(float)
        frame["Female"] = (X["Gender"] == "Female").astype(float)
        return frame

    def get_feature_names_out(self, input_features=None):
        return None


def lda_baseline_preprocessor():
    num = [c for c in RAW_NUM + RAW_BIN + [PRODUCTS]]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), RAW_CAT),
        ]
    )


def save_table(df, name):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    with open(OUT / f"{name}.md", "w") as fh:
        fh.write(df.to_markdown(index=False))


def tuned(pipeline):
    from sklearn.model_selection import TunedThresholdClassifierCV

    return TunedThresholdClassifierCV(pipeline, scoring="f1", cv=inner_cv(), thresholds=101, random_state=SEED)


def evaluate(name, model, X, y, cv):
    import time

    from sklearn.base import clone
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    rows = []
    start = time.time()
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        est = clone(model).fit(X.iloc[tr], y[tr])
        pred = est.predict(X.iloc[te])
        try:
            proba = est.predict_proba(X.iloc[te])[:, 1]
        except AttributeError:
            proba = est.decision_function(X.iloc[te])
        rows.append({
            "modelo": name,
            "fold": fold,
            "f1": f1_score(y[te], pred),
            "precision": precision_score(y[te], pred, zero_division=0),
            "recall": recall_score(y[te], pred),
            "auc": roc_auc_score(y[te], proba) if proba is not None else np.nan,
            "umbral": getattr(est, "best_threshold_", 0.5),
        })
    frame = pd.DataFrame(rows)
    frame["segundos"] = time.time() - start
    return frame


def summarise(folds):
    agg = folds.groupby("modelo", sort=False).agg(
        F1=("f1", "mean"), F1_sd=("f1", "std"), precision=("precision", "mean"), recall=("recall", "mean"),
        AUC=("auc", "mean"), umbral=("umbral", "mean"), segundos=("segundos", "first"),
    ).reset_index()
    return agg.round({"F1": 4, "F1_sd": 4, "precision": 3, "recall": 3, "AUC": 4, "umbral": 3, "segundos": 0})
