import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import FIGS, OUT, save_table

TEST_TRAIN_RATIO = 0.25
PAIRS = [
    ("LDA ejemplo (umbral 0,5)", "LDA ejemplo + umbral"),
    ("Regresión logística (variables originales)", "Regresión logística + variables nuevas"),
    ("NB | gaussiano", "NB | MDLP (Fayyad-Irani)"),
    ("NB | igual frecuencia 10", "NB | MDLP (Fayyad-Irani)"),
    ("LGBM | mediana, originales", "LGBM | sin imputar (NaN nativo), originales"),
    ("LGBM | sin imputar + indicadores + nuevas", "LGBM | sin imputar (NaN nativo), originales"),
    ("RL | completo con mediana", "LGBM | sin imputar (NaN nativo), originales"),
    ("Random Forest", "LGBM | sin imputar (NaN nativo), originales"),
    ("XGBoost", "LGBM | sin imputar (NaN nativo), originales"),
    ("Votación suave RL + LGBM + RF", "LGBM | sin imputar (NaN nativo), originales"),
    ("Votación suave LGBM + XGB + RF", "LGBM | sin imputar (NaN nativo), originales"),
    ("LGBM | sin variables de poco valor", "LGBM | todas"),
    ("LGBM | sin imputar (NaN nativo), originales", "LGBM ajustado (búsqueda anidada)"),
    ("Votación suave RL + LGBM + RF", "LGBM ajustado (búsqueda anidada)"),
    ("RL | envolvente SFS forward", "RL | + variables nuevas (completo)"),
    ("RL | iterativa + indicadores", "RL | + productos one-hot"),
    ("NB | igual amplitud 10", "NB | MDLP (Fayyad-Irani)"),
    ("NB | igual frecuencia 5", "NB | MDLP (Fayyad-Irani)"),
    ("XGBoost", "XGB | sin imputar (NaN nativo), originales"),
    ("XGB | sin imputar (NaN nativo), originales", "LGBM | sin imputar (NaN nativo), originales"),
]
LABELS = {
    "LDA ejemplo (umbral 0,5)": "LDA del ejemplo, umbral 0,5",
    "LDA ejemplo + umbral": "LDA del ejemplo, umbral ajustado",
    "Naive Bayes gaussiano": "NB gaussiano",
    "Naive Bayes + discretización (10 frec.)": "NB categórico, igual frecuencia 10",
    "NB | MDLP (Fayyad-Irani)": "NB categórico, MDLP",
    "Regresión logística (variables originales)": "Regresión logística, variables originales",
    "Regresión logística + variables nuevas": "Regresión logística, transformador completo",
    "LightGBM": "LightGBM, transformador completo",
    "XGBoost": "XGBoost, transformador completo",
    "LGBM | sin imputar (NaN nativo), originales": "LightGBM sin imputar, originales (elegido)",
    "XGB | sin imputar (NaN nativo), originales": "XGBoost sin imputar, originales",
    "Votación suave RL + LGBM + RF": "Votación RL + LightGBM + RF",
    "Votación suave LGBM + XGB + RF": "Votación LightGBM + XGBoost + RF",
    "LGBM ajustado (búsqueda anidada)": "LightGBM ajustado (CV anidada, 5 particiones)",
}


def corrected_ttest(a, b):
    d = b - a
    n = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / n + TEST_TRAIN_RATIO) * var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return d.mean(), t, p


def main():
    frames = [pd.read_csv(OUT / f) for f in ("models_folds.csv", "preproc_folds.csv", "selection_folds.csv", "tuning_folds.csv") if (OUT / f).exists()]
    allf = pd.concat(frames).drop_duplicates(subset=["modelo", "fold"], keep="last")
    wide = allf.pivot(index="fold", columns="modelo", values="f1")
    rows = []
    for a, b in PAIRS:
        if a not in wide or b not in wide:
            continue
        both = wide[[a, b]].dropna()
        diff, t, p = corrected_ttest(both[a].to_numpy(), both[b].to_numpy())
        wins = int((both[b] > both[a]).sum())
        rows.append({"A": a, "B": b, "particiones": len(both), "F1_A": round(both[a].mean(), 4), "F1_B": round(both[b].mean(), 4), "F1_B_menos_A": round(diff, 4), "t_corregido": round(t, 2), "p": round(p, 4), "B_gana_en": f"{wins}/{len(both)}"})
    table = pd.DataFrame(rows)
    save_table(table, "stats_pairs")
    print(table.to_string(index=False))

    main_models = pd.read_csv(OUT / "models_summary.csv")
    extra = pd.concat([pd.read_csv(OUT / f) for f in ("preproc_summary.csv", "tuning_summary.csv") if (OUT / f).exists()])
    keep = ["NB | MDLP (Fayyad-Irani)", "LGBM | sin imputar (NaN nativo), originales", "XGB | sin imputar (NaN nativo), originales"] + list(extra["modelo"][extra["modelo"].str.startswith(("Votación", "LGBM ajustado"))])
    plot = pd.concat([main_models[~main_models["modelo"].str.startswith(("ZeroR", "Todo"))], extra[extra["modelo"].isin(keep)]])
    plot = plot.sort_values("F1")
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    colors = ["#c0392b" if m.startswith(("LGBM", "Votación")) else "#2c7fb8" for m in plot["modelo"]]
    ax.errorbar(plot["F1"], range(len(plot)), xerr=plot["F1_sd"], fmt="none", ecolor="#999", lw=1)
    ax.scatter(plot["F1"], range(len(plot)), c=colors, zorder=3, s=22)
    ax.set_yticks(range(len(plot)), [LABELS.get(m, m) for m in plot["modelo"]], fontsize=7.5)
    ax.axvline(0.3385, color="grey", ls=":", lw=0.8)
    ax.text(0.341, 0.2, "todo 1", fontsize=6, color="grey")
    ax.set_xlabel("F1 media en validación cruzada (± desviación entre particiones)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_modelos.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
