"""Read the rounded cells of published Figure 9 and vary the averaging unit."""
from pathlib import Path
import re

import pandas as pd
import pymupdf

HERE = Path(__file__).resolve().parent
NAMES = {
    "UCI": "UCI/HAPT",
    "MotionSense": "MotionSense",
    "KuHar": "KuHar",
    "RealWorld_Thigh": "RealWorld",
    "RealWorld_Waist": "RealWorld",
    "WISDM": "WISDM",
    "HAPT": "UCI/HAPT",
}
MODES = ["freeze", "finetune", "scratch"]


def read_figure():
    with pymupdf.open(HERE.parents[2] / "data/SwAV_HAR_PFG2602.pdf") as document:
        text = document[32].get_text()
    cells = text.split("Freeze\nFine-tuning\nScratch\n")[1].split("LODO —")[0].splitlines()
    assert cells[:len(NAMES)] == list(NAMES)
    values = cells[len(NAMES):]
    assert len(values) == 3 * len(NAMES) and all(re.fullmatch(r"0,\d{3}", v) for v in values)
    numbers = [float(v.replace(",", ".")) for v in values]
    data = pd.DataFrame([numbers[i:i+3] for i in range(0, len(numbers), 3)], columns=MODES)
    return data.assign(target=list(NAMES), family=list(NAMES.values()))


if __name__ == "__main__":
    data = read_figure()
    data.to_csv(HERE / "lodo_figure9.csv", index=False)
    singleton = ~data.family.isin(["UCI/HAPT", "RealWorld"])
    result = pd.DataFrame({
        "seven_named_targets": data[MODES].mean(),
        "five_equal_families": data.groupby("family")[MODES].mean().mean(),
        "three_targets_without_named_sibling": data.loc[singleton, MODES].mean(),
    }).T
    result["finetune_minus_scratch"] = result.finetune - result.scratch
    result.to_csv(HERE / "lodo_figure9_summary.csv", index_label="scope")
    print(result.round(4))
