"""Independent score recomputation from archived external-case predictions.

No refitting, raw-signal processing, parameter selection, or new test set.
Outputs belong to this review directory, never overwrite the original studies.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent / "imu_next"


def macro_f1(y, p):
    n = int(max(y.max(), p.max())) + 1
    cm = np.bincount(y.astype(int)*n + p.astype(int), minlength=n*n).reshape(n, n)
    denom = cm.sum(0) + cm.sum(1)
    used = denom > 0
    return float((2*np.diag(cm)[used] / denom[used]).mean())


def main():
    folder = STUDIES / "motionsense_uniform_units_20261202"
    z = np.load(folder / "predictions.npz")
    truth = z["truth"]
    rows = []
    for train in ("full", "dedup"):
        for unit in ("g", "si"):
            pred = z[train + "_" + unit]
            rows.append({"train": train, "unit": unit,
                         "test_rows": len(truth), "correct": int((pred == truth).sum()),
                         "accuracy_pct": float((pred == truth).mean()*100),
                         "macro_f1_pct": macro_f1(truth, pred)*100,
                         "copy_correct": int((pred[z["copy"]] == truth[z["copy"]]).sum()),
                         "noncopy_correct": int((pred[~z["copy"]] == truth[~z["copy"]]).sum())})
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "natural_project_scores_verified.csv", index=False)
    gains = table.pivot(index="train", columns="unit", values="accuracy_pct")
    gain_full = float(gains.loc["full", "si"] - gains.loc["full", "g"])
    gain_dedup = float(gains.loc["dedup", "si"] - gains.loc["dedup", "g"])

    folder = STUDIES / "external_context_20261202"
    z2 = np.load(folder / "alias_refit_predictions.npz")
    y = z2["truth"]
    cells = []
    for key in z2.files:
        if z2[key].ndim != 2:
            continue
        parts = key.split("_")
        # Names are variable length (common_g and context_only).
        mirror = int(parts[0])
        recipe = parts[-3]
        transform = "_".join(parts[1:-3])
        for seed_index, pred in enumerate(z2[key]):
            cells.append({"mirror": mirror, "transform": transform, "recipe": recipe,
                          "acc_same": parts[-2] == "True", "context_same": parts[-1] == "True",
                          "seed_index": seed_index, "f1_pct": macro_f1(y, pred)*100})
    df = pd.DataFrame(cells)
    grouped = df.groupby(["transform", "recipe", "acc_same", "context_same"]).f1_pct.mean().reset_index()
    grouped.to_csv(HERE / "external_context_cells_verified.csv", index=False)
    p = grouped[grouped["transform"] != "context_only"].pivot(
        index=["recipe", "acc_same", "context_same"], columns="transform", values="f1_pct")
    p["common_g_minus_mixed_pp"] = p.common_g - p.mixed
    p.to_csv(HERE / "external_context_gains_verified.csv")
    # Check against the published summary without importing its scoring code.
    assert len(y) == 536 and len(np.unique(z2["person"])) == 24
    assert rows[0]["correct"] == 191168 and rows[1]["correct"] == 198559
    assert rows[2]["correct"] == 190332 and rows[3]["correct"] == 197979
    output = {"evidence": "archived_predictions_recomputed_without_retraining",
              "source_commit": "5fb32c4f0a755146ff0dedc12738dcefa375ed22",
              "natural_project_test_rows": len(truth),
              "natural_project_gain_full_pp": gain_full,
              "natural_project_gain_dedup_pp": gain_dedup,
              "natural_project_change_in_gain_pp": gain_dedup - gain_full,
              "natural_project_rank_reversal": bool(gain_full * gain_dedup < 0),
              "external_control_test_rows": len(y),
              "external_control_interpretation": "Independent acquisition, researcher-imposed context replication and unit-source composition."}
    (HERE / "external_verification.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    print(p.to_string())


if __name__ == "__main__":
    main()
