import sys
import warnings

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from xgboost import XGBClassifier

from common import N_JOBS, SEED, ChurnFeatures, evaluate, load, outer_cv, save_table, summarise, tuned, xy
from mdlp import MDLPDiscretizer

warnings.filterwarnings("ignore")
CONTINUOUS = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
MAX_CATS = 64


def lgbm():
    return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, verbose=-1)


def xgb():
    return XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                         reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss")


def lr():
    return LogisticRegression(max_iter=2000)


def discretised_nb(discretiser):
    raw = ChurnFeatures(impute="iterative", engineered=False, products_onehot=False, indicators=False)
    raw.set_output(transform="pandas")
    disc = ColumnTransformer([("d", discretiser, CONTINUOUS)], remainder="passthrough")
    return tuned(Pipeline([("fe", raw), ("disc", disc), ("clf", CategoricalNB(min_categories=MAX_CATS))]))


def variants():
    def lr_pipe(**kw):
        return tuned(Pipeline([("fe", ChurnFeatures(**kw)), ("sc", StandardScaler()), ("clf", lr())]))

    def gb_pipe(**kw):
        return tuned(Pipeline([("fe", ChurnFeatures(**kw)), ("clf", lgbm())]))

    raw = dict(engineered=False, products_onehot=False, indicators=False)
    return {
        "RL | mediana, originales": lr_pipe(impute="median", **raw),
        "RL | iterativa, originales": lr_pipe(impute="iterative", **raw),
        "RL | iterativa + indicadores": lr_pipe(impute="iterative", engineered=False, products_onehot=False, indicators=True),
        "RL | + productos one-hot": lr_pipe(impute="iterative", engineered=False, products_onehot=True, indicators=True),
        "RL | + variables nuevas (completo)": lr_pipe(impute="iterative"),
        "RL | completo con mediana": lr_pipe(impute="median"),
        "LGBM | mediana, originales": gb_pipe(impute="median", **raw),
        "LGBM | sin imputar (NaN nativo), originales": gb_pipe(impute="none", **raw),
        "LGBM | sin imputar + indicadores + nuevas": gb_pipe(impute="none"),
        "LGBM | iterativa + indicadores + nuevas": gb_pipe(impute="iterative"),
        "XGB | sin imputar (NaN nativo), originales": tuned(Pipeline([("fe", ChurnFeatures(impute="none", **raw)), ("clf", xgb())])),
        "NB | gaussiano": tuned(Pipeline([("fe", ChurnFeatures(impute="iterative", **raw)), ("clf", GaussianNB())])),
        "NB | igual amplitud 10": discretised_nb(KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="uniform")),
        "NB | igual frecuencia 10": discretised_nb(KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf")),
        "NB | igual frecuencia 5": discretised_nb(KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf")),
        "NB | MDLP (Fayyad-Irani)": discretised_nb(MDLPDiscretizer()),
    }


def main():
    train, _ = load()
    X, y = xy(train)
    cv = outer_cv(repeats=3)
    only = sys.argv[1:]
    frames = []
    for name, model in variants().items():
        if only and not any(name.startswith(o) for o in only):
            continue
        folds = evaluate(name, model, X, y, cv)
        frames.append(folds)
        print(summarise(folds).to_string(index=False, header=False), flush=True)
    allf = pd.concat(frames)
    if only:
        old = pd.read_csv("../out/preproc_folds.csv")
        allf = pd.concat([old[~old["modelo"].isin(allf["modelo"].unique())], allf])
        order = list(variants())
        allf = allf.sort_values(["modelo", "fold"], key=lambda c: c.map(order.index) if c.name == "modelo" else c)
    allf.to_csv("../out/preproc_folds.csv", index=False)
    save_table(summarise(allf), "preproc_summary")


if __name__ == "__main__":
    main()
