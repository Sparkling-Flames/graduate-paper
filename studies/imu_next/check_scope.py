"""Compare the sampled class mix with the test supports saved in notebook 03."""
import argparse
import json
from pathlib import Path
import re

import pandas as pd

HERE = Path(__file__).resolve().parent


def published_support(cache):
    path = cache / "03-Proposed_Approach_classification.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    support = {}
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            report = "".join(output.get("text", []))
            if "f1-score" not in report or "137026" not in report:
                continue
            for label, count in re.findall(
                r"^\s*([^\n]+?\+[^\n]+?)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+(\d+)\s*$",
                report, re.MULTILINE,
            ):
                support[label.strip()] = int(count)
    assert len(support) == 15 and sum(support.values()) == 137026
    return pd.Series(support, name="author_test_windows")


def run(cache):
    folder = HERE / "classifier"
    rows = pd.read_csv(folder / "record_support.csv")
    mix = rows.groupby("label").agg(sampled_records=("record", "size"),
                                     sampled_windows=("usable", "sum"))
    mix = mix.join(published_support(cache), how="outer", validate="1:1")
    assert mix.notna().all().all()
    mix.to_csv(HERE / "class_support.csv", index_label="label")

    predictions = pd.read_csv(folder / "predictions.csv")
    predictions["split"] = predictions.split.where(~predictions.split.str.startswith("official_"),
                                                   "official_pooled")
    output = []
    for split, group in predictions.groupby("split"):
        per_class = group.assign(native_correct=group.native.eq(group.label),
                                 common_g_correct=group.common_g.eq(group.label)).groupby("label").agg(
                                     native_recall=("native_correct", "mean"),
                                     common_g_recall=("common_g_correct", "mean"))
        # Only classes observed on this test side can receive evaluation weight.
        per_class = per_class.join(mix.author_test_windows)
        weights = per_class.author_test_windows / per_class.author_test_windows.sum()
        a = (per_class.native_recall * weights).sum()
        b = (per_class.common_g_recall * weights).sum()
        output.append(dict(split=split, covered_classes=len(weights),
                           author_weight_covered=per_class.author_test_windows.sum()/mix.author_test_windows.sum(),
                           native_weighted_recall=a, common_g_weighted_recall=b, delta=b-a))
    pd.DataFrame(output).to_csv(HERE / "class_mix_sensitivity.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    run(parser.parse_args().cache)
