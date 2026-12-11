import numpy as np

from common import OUT, load
from mdlp import _mdlp_cuts


def main():
    train, _ = load()
    lines = []
    for col in ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]:
        sub = train[[col, "Exited"]].dropna()
        cuts = _mdlp_cuts(sub[col].to_numpy(float), sub["Exited"].to_numpy(), 2)
        rates = sub.groupby(np.searchsorted(cuts, sub[col].to_numpy(), side="right"))["Exited"].agg(["mean", "count"]).round(3)
        lines.append(f"{col}: {len(cuts)} cortes {[round(float(c), 1) for c in cuts]} | tasa y n por tramo {rates.to_dict('records')}")
    (OUT / "mdlp_cuts.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
