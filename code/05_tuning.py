import json
import sys
import warnings

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import N_JOBS, OUT, SEED, ChurnFeatures, evaluate, load, outer_cv, save_table, summarise, tuned, xy

warnings.filterwarnings("ignore")
N_ITER = 20

LGBM_SPACE = {
    "clf__n_estimators": [200, 300, 400, 600, 800],
    "clf__learning_rate": [0.01, 0.02, 0.03, 0.05],
    "clf__num_leaves": [7, 15, 31],
    "clf__min_child_samples": [10, 20, 40, 80],
    "clf__colsample_bytree": [0.6, 0.8, 1.0],
    "clf__subsample": [0.7, 0.8, 1.0],
    "clf__reg_lambda": [0.0, 1.0, 5.0, 10.0],
}


class SearchThenThreshold(BaseEstimator, ClassifierMixin):
    def __init__(self, pipeline=None, space=None, n_iter=N_ITER):
        self.pipeline = pipeline
        self.space = space
        self.n_iter = n_iter

    def fit(self, X, y):
        search = RandomizedSearchCV(self.pipeline, self.space, n_iter=self.n_iter, scoring="neg_log_loss",
                                    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 2), random_state=SEED, n_jobs=1, refit=False)
        search.fit(X, y)
        self.best_params_ = search.best_params_
        self.model_ = tuned(clone(self.pipeline).set_params(**self.best_params_)).fit(X, y)
        self.best_threshold_ = self.model_.best_threshold_
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def lgbm(**kw):
    base = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, verbose=-1)
    base.update(kw)
    return LGBMClassifier(**base)


RAW = dict(impute="none", engineered=False, products_onehot=False, indicators=False)


def lgbm_pipe(**kw):
    return Pipeline([("fe", ChurnFeatures(**RAW)), ("clf", lgbm(**kw))])


def lr_pipe():
    return Pipeline([("fe", ChurnFeatures()), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))])


def rf_pipe():
    return Pipeline([("fe", ChurnFeatures()), ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=N_JOBS, random_state=SEED))])


def xgb_pipe():
    return Pipeline([("fe", ChurnFeatures(**RAW)), ("clf", XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss"))])


def candidates():
    return {
        "LGBM ajustado (búsqueda anidada)": SearchThenThreshold(lgbm_pipe(), LGBM_SPACE),
        "Votación suave RL + LGBM + RF": tuned(VotingClassifier([("lr", lr_pipe()), ("lgbm", lgbm_pipe()), ("rf", rf_pipe())], voting="soft")),
        "Votación suave LGBM + XGB + RF": tuned(VotingClassifier([("lgbm", lgbm_pipe()), ("xgb", xgb_pipe()), ("rf", rf_pipe())], voting="soft")),
    }


def main():
    train, _ = load()
    X, y = xy(train)
    only = sys.argv[1:]
    frames = []
    for name, model in candidates().items():
        if only and not any(name.startswith(o) for o in only):
            continue
        cv = outer_cv(repeats=1) if isinstance(model, SearchThenThreshold) else outer_cv(repeats=3)
        folds = evaluate(name, model, X, y, cv)
        frames.append(folds)
        print(summarise(folds).to_string(index=False, header=False), flush=True)
    allf = pd.concat(frames)
    allf.to_csv(OUT / "tuning_folds.csv", index=False)
    save_table(summarise(allf), "tuning_summary")
    if not only or any(o.startswith("LGBM") for o in only):
        full = SearchThenThreshold(lgbm_pipe(), LGBM_SPACE).fit(X, y)
        (OUT / "lgbm_best_params.json").write_text(json.dumps({**{k: (float(v) if isinstance(v, float) else v) for k, v in full.best_params_.items()}, "threshold": float(full.best_threshold_)}, indent=1))
        print(full.best_params_, full.best_threshold_)


if __name__ == "__main__":
    main()
