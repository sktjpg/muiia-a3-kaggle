import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from common import FIGS, MISSING_COLS, OUT, RAW_NUM, SEED, TARGET, load, save_table

CHURN = "#c0392b"
STAY = "#2c7fb8"


def cramers_v(table):
    chi2, p, _, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return np.sqrt(chi2 / (n * k)), chi2, p


def categorical_summary(train):
    rows = []
    for col in ["Geography", "Gender", "NumOfProducts", "IsActiveMember", "HasCrCard", "Tenure"]:
        sub = train.dropna(subset=[col])
        table = pd.crosstab(sub[col], sub[TARGET])
        v, chi2, p = cramers_v(table)
        rates = sub.groupby(col)[TARGET].mean().round(3).to_dict()
        rows.append({"variable": col, "chi2": round(chi2, 1), "p": f"{p:.1e}", "cramer_v": round(v, 3), "tasa_baja_por_nivel": str(rates)})
    return pd.DataFrame(rows)


def numeric_summary(train):
    rows = []
    for col in RAW_NUM:
        sub = train.dropna(subset=[col])
        a = sub.loc[sub[TARGET] == 1, col]
        b = sub.loc[sub[TARGET] == 0, col]
        u = stats.mannwhitneyu(a, b)
        q1, q3 = sub[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outl = ((sub[col] < q1 - 1.5 * iqr) | (sub[col] > q3 + 1.5 * iqr)).sum()
        rows.append({
            "variable": col,
            "media_baja": round(a.mean(), 1),
            "media_sigue": round(b.mean(), 1),
            "spearman_con_Exited": round(stats.spearmanr(sub[col], sub[TARGET]).statistic, 3),
            "p_mann_whitney": f"{u.pvalue:.1e}",
            "atipicos_IQR": int(outl),
            "asimetria": round(stats.skew(sub[col]), 2),
        })
    return pd.DataFrame(rows)


def missing_summary(train, test):
    rows = []
    for col in MISSING_COLS + ["Surname"]:
        miss = train[col].isna()
        table = pd.crosstab(miss, train[TARGET])
        _, p_target, _, _ = stats.chi2_contingency(table)
        geo = pd.crosstab(miss, train["Geography"])
        _, p_geo, _, _ = stats.chi2_contingency(geo)
        rows.append({
            "variable": col,
            "faltan_train": int(miss.sum()),
            "pct_train": round(100 * miss.mean(), 1),
            "pct_test": round(100 * test[col].isna().mean(), 1),
            "tasa_baja_si_falta": round(train.loc[miss, TARGET].mean(), 3),
            "tasa_baja_si_no": round(train.loc[~miss, TARGET].mean(), 3),
            "p_chi2_vs_Exited": round(p_target, 3),
            "p_chi2_vs_Geography": round(p_geo, 3),
        })
    per_row = train[MISSING_COLS].isna().sum(axis=1).value_counts().sort_index()
    return pd.DataFrame(rows), per_row


def mutual_information(train):
    frame = train.drop(columns=["CustomerId", "Surname", TARGET]).copy()
    frame["Geography"] = frame["Geography"].map({"France": 0, "Germany": 1, "Spain": 2})
    frame["Gender"] = (frame["Gender"] == "Female").astype(int)
    frame = frame.fillna(frame.median())
    discrete = [c in ("Geography", "Gender", "NumOfProducts", "HasCrCard", "IsActiveMember", "Tenure") for c in frame.columns]
    mi = mutual_info_classif(frame, train[TARGET], discrete_features=discrete, random_state=SEED)
    return pd.DataFrame({"variable": frame.columns, "MI": mi.round(4)}).sort_values("MI", ascending=False)


def rate_bar(ax, train, col, title, order=None):
    sub = train.dropna(subset=[col])
    grp = sub.groupby(col)[TARGET].agg(["mean", "count"])
    if order is not None:
        grp = grp.loc[order]
    labels = [str(int(i)) if isinstance(i, float) else str(i) for i in grp.index]
    bars = ax.bar(labels, grp["mean"], color=CHURN, alpha=0.85)
    for bar, n in zip(bars, grp["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"n={n}", ha="center", fontsize=7)
    ax.axhline(train[TARGET].mean(), color="grey", ls="--", lw=0.8)
    ax.set_ylim(0, 1.1)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("tasa de baja", fontsize=8)
    ax.tick_params(labelsize=7)


def figure_categorical(train):
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    rate_bar(axes[0], train, "Geography", "País", ["France", "Germany", "Spain"])
    rate_bar(axes[1], train, "Gender", "Género")
    rate_bar(axes[2], train, "NumOfProducts", "Nº de productos")
    rate_bar(axes[3], train, "IsActiveMember", "Miembro activo")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_categoricas.png", dpi=170)
    plt.close(fig)


def figure_numeric(train):
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    for ax, col, title in zip(axes, ["Age", "Balance", "CreditScore", "EstimatedSalary"], ["Edad", "Saldo", "CreditScore", "Salario estimado"]):
        sub = train.dropna(subset=[col])
        bins = 40
        ax.hist(sub.loc[sub[TARGET] == 0, col], bins=bins, color=STAY, alpha=0.55, density=True, label="sigue (0)")
        ax.hist(sub.loc[sub[TARGET] == 1, col], bins=bins, color=CHURN, alpha=0.55, density=True, label="baja (1)")
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_numericas.png", dpi=170)
    plt.close(fig)


SHORT = {"CreditScore": "CreditScore", "Age": "Age", "Tenure": "Tenure", "Balance": "Balance", "NumOfProducts": "Products",
         "HasCrCard": "CrCard", "IsActiveMember": "Active", "EstimatedSalary": "Salary", TARGET: "Exited"}


def figure_interactions(train):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), gridspec_kw={"width_ratios": [1.15, 0.7, 1.35]})
    age_bins = pd.cut(train["Age"], [17, 30, 40, 50, 60, 100], labels=["18-30", "31-40", "41-50", "51-60", ">60"])
    pivot = train.assign(edad=age_bins).pivot_table(index="IsActiveMember", columns="edad", values=TARGET, aggfunc="mean", observed=True)
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Reds", cbar=False, ax=axes[0], annot_kws={"size": 9})
    axes[0].set_title("Tasa de baja: actividad x edad", fontsize=10)
    axes[0].tick_params(labelsize=8.5)
    axes[0].set_xlabel("edad", fontsize=9)
    axes[0].set_ylabel("miembro activo", fontsize=9)
    sub = train.dropna(subset=["Balance"])
    zero = pd.crosstab(sub["Geography"], sub["Balance"] == 0, normalize="index")[True]
    axes[1].bar(zero.index, zero.values, color=STAY)
    axes[1].set_title("Proporción con saldo 0 por país", fontsize=10)
    axes[1].tick_params(labelsize=8.5)
    num = train[list(SHORT)].rename(columns=SHORT)
    corr = num.corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=axes[2], cbar=False, annot=True, fmt=".2f",
                annot_kws={"size": 8})
    axes[2].set_title("Correlación de Spearman", fontsize=10)
    axes[2].tick_params(labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_interacciones.png", dpi=170)
    plt.close(fig)


def main():
    FIGS.mkdir(exist_ok=True)
    train, test = load()
    lines = [
        f"train {train.shape} test {test.shape}",
        f"tasa de baja {train[TARGET].mean():.4f} ({train[TARGET].sum()} de {len(train)})",
        f"CustomerId duplicados {train.CustomerId.duplicated().sum()}, solapamiento train-test {len(set(train.CustomerId) & set(test.CustomerId))}",
        f"filas duplicadas sin id {train.drop(columns=['CustomerId']).duplicated().sum()}",
        f"apellidos distintos {train.Surname.nunique()}",
        f"filas completas {(train[MISSING_COLS].notna().all(axis=1)).mean():.4f}",
        f"saldo 0 en Alemania {(train.loc[train.Geography=='Germany','Balance']==0).sum()}",
        f"NumOfProducts 3-4: {(train.NumOfProducts>=3).sum()} clientes, tasa {train.loc[train.NumOfProducts>=3, TARGET].mean():.3f}",
        f"edad max {train.Age.max()}, >80: {(train.Age>80).sum()}; salario min {train.EstimatedSalary.min()}",
        f"pandas describe:\n{train.describe().T.round(2).to_string()}",
    ]
    cat = categorical_summary(train)
    num = numeric_summary(train)
    miss, per_row = missing_summary(train, test)
    mi = mutual_information(train)
    lines.append(f"faltantes por fila:\n{per_row.to_string()}")
    lines.append(f"MI:\n{mi.to_string(index=False)}")
    save_table(cat, "eda_categoricas")
    save_table(num, "eda_numericas")
    save_table(miss, "eda_faltantes")
    save_table(mi, "eda_mi")
    (OUT / "eda.txt").write_text("\n".join(lines) + "\n\n" + cat.to_string() + "\n\n" + num.to_string() + "\n\n" + miss.to_string() + "\n")
    figure_categorical(train)
    figure_numeric(train)
    figure_interactions(train)
    print((OUT / "eda.txt").read_text())


if __name__ == "__main__":
    main()
