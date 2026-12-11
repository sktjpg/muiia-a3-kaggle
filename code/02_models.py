import sys

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import N_JOBS, RAW_NUM, SEED, ChurnFeatures, evaluate, lda_baseline_preprocessor, load, outer_cv, save_table, summarise, tuned, xy


def fe(**kw):
    return ChurnFeatures(**kw)


def candidates():
    raw = dict(engineered=False, products_onehot=False, indicators=False)
    return {
        "ZeroR (todo 0)": DummyClassifier(strategy="most_frequent"),
        "Todo 1": DummyClassifier(strategy="constant", constant=1),
        "LDA ejemplo (umbral 0,5)": Pipeline([("pre", lda_baseline_preprocessor()), ("clf", LinearDiscriminantAnalysis())]),
        "LDA ejemplo + umbral": tuned(Pipeline([("pre", lda_baseline_preprocessor()), ("clf", LinearDiscriminantAnalysis())])),
        "Naive Bayes gaussiano": tuned(Pipeline([("fe", fe(**raw)), ("clf", GaussianNB())])),
        "Naive Bayes + discretización (10 frec.)": tuned(Pipeline([("fe", fe(**raw).set_output(transform="pandas")), ("disc", ColumnTransformer([("d", KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf"), RAW_NUM)], remainder="passthrough")), ("clf", CategoricalNB(min_categories=64))])),
        "Regresión logística (variables originales)": tuned(Pipeline([("fe", fe(**raw)), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])),
        "Regresión logística + variables nuevas": tuned(Pipeline([("fe", fe()), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=1.0))])),
        "kNN (k=25)": tuned(Pipeline([("fe", fe()), ("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=25, weights="distance"))])),
        "Árbol CART (prof. 6)": tuned(Pipeline([("fe", fe()), ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=SEED))])),
        "SVM RBF": tuned(Pipeline([("fe", fe()), ("sc", StandardScaler()), ("clf", SVC(C=1.0, gamma="scale", random_state=SEED))])),
        "MLP (32-16)": tuned(Pipeline([("fe", fe()), ("sc", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=600, early_stopping=True, random_state=SEED))])),
        "Random Forest": tuned(Pipeline([("fe", fe()), ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", n_jobs=N_JOBS, random_state=SEED))])),
        "HistGradientBoosting": tuned(Pipeline([("fe", fe()), ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED))])),
        "LightGBM": tuned(Pipeline([("fe", fe()), ("clf", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, verbose=-1))])),
        "XGBoost": tuned(Pipeline([("fe", fe()), ("clf", XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss"))])),
    }


def main():
    train, _ = load()
    X, y = xy(train)
    cv = outer_cv(repeats=3)
    only = sys.argv[1:]
    frames = []
    for name, model in candidates().items():
        if only and name not in only:
            continue
        folds = evaluate(name, model, X, y, cv)
        frames.append(folds)
        print(summarise(folds).to_string(index=False, header=False), flush=True)
    allf = pd.concat(frames)
    if only:
        old = pd.read_csv("../out/models_folds.csv")
        allf = pd.concat([old[~old["modelo"].isin(only)], allf])
        order = list(candidates())
        allf = allf.sort_values(["modelo", "fold"], key=lambda c: c.map(order.index) if c.name == "modelo" else c)
    allf.to_csv("../out/models_folds.csv", index=False)
    save_table(summarise(allf), "models_summary")
    print(summarise(allf).to_string(index=False))


if __name__ == "__main__":
    main()
