import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import OUT, save_table

GRID = np.round(np.arange(0.20, 0.505, 0.01), 2)
RANGE = (0.25, 0.45)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "lgbm_default"
    oof = pd.read_csv(OUT / f"oof_{name}.csv")
    f1 = [f1_score(oof["Exited"], (oof["oof_proba"] >= t).astype(int)) for t in GRID]
    table = pd.DataFrame({"umbral": GRID, "F1_fuera_de_particion": np.round(f1, 4)})
    save_table(table, f"threshold_grid_{name}")
    inside = table[(table["umbral"] >= RANGE[0]) & (table["umbral"] <= RANGE[1])]
    best = table.loc[table["F1_fuera_de_particion"].idxmax()]
    print(f"F1 en [{RANGE[0]}, {RANGE[1]}]: {inside['F1_fuera_de_particion'].min()} a {inside['F1_fuera_de_particion'].max()}; máximo {best['F1_fuera_de_particion']} en {best['umbral']}")


if __name__ == "__main__":
    main()
