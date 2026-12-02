"""Replay the published Wi-Fi feature on the official validation package."""
import argparse
import ast
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from sources import align


def read_functions(cache):
    cells = json.loads((cache / "wifi.ipynb").read_text(encoding="utf-8"))["cells"]
    texts = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    texts.append((cache / "prepare.py").read_text(encoding="utf-8"))
    names = {
        "normalize_epoch_time", "fillna_agg_by_label", "get_strongest_ssid_by_rssi",
        "limit_most_strongest", "sort_by_most_strongets_rssi", "drop_duplicates_ssid",
        "concat_ssid", "concat_normalized_bssid", "create_wifi_features",
    }
    functions = []
    for source in texts:
        try:
            nodes = ast.parse(source).body
        except SyntaxError:
            continue  # Notebook shell commands are outside the feature functions.
        functions.extend(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name in names)
    assert len(functions) == len(names) and {node.name for node in functions} == names
    scope = {"np": np, "pd": pd}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "published_shl_features", "exec"), scope)
    return scope


def compare(original, labels, open_wifi, contexts=None, session=None):
    with open_wifi() as lines:
        ours = align(labels.sort_index(), lines).dropna(subset=["wifi"])
    columns = ["epoch_time", "i1", "i2", "unknown", "BSSID", "SSID", "RSSI", "freq", "Capabilities"]
    rows = []
    with open_wifi() as lines:
        for line in lines:
            if not line.strip(b"\x00\r\n"):
                continue
            values = line.decode().strip("\r\n").split(";")
            assert (len(values) - 4) % 5 == 0
            rows.extend(values[:4] + values[i:i + 5] for i in range(4, len(values), 5))
    if not rows:
        assert ours.empty
        return [len(labels), 0, 0, 0]
    access_points = pd.DataFrame(rows, columns=columns)
    for column in ["epoch_time", "i1", "i2", "unknown", "RSSI", "freq"]:
        access_points[column] = pd.to_numeric(access_points[column])
    access_points["epoch_time_id"] = access_points.epoch_time.round(-3)
    features = original["create_wifi_features"](access_points)
    published = original["fillna_agg_by_label"](features, labels.reset_index(drop=True))
    published.index = published.epoch_time_id.astype("int64") // 1000
    reference = published.BSSID.reindex(ours.index).map(lambda value: "|".join(value) if isinstance(value, list) else "")
    result = [len(labels), len(ours), int(reference.eq(ours.wifi).sum()), int((ours.index != ours.donor).sum())]
    assert result[1] == result[2], result
    if contexts is not None:
        values = published.drop(columns="epoch_time_id").reindex(ours.index).copy()
        assert len(values.columns) == 6
        def category(value):
            if isinstance(value, list):
                return "V:" + "|".join(value)
            return "M:" if pd.isna(value) else "V:" + str(value)
        for field in values:
            values[field] = values[field].map(category)
        values["second"] = values.index
        values["session"] = session if session is not None else (values.index // 86400).astype(str)
        contexts.append(values.set_index(["session", "second"]))
    return result


def verify(cache, cohort=None, contexts=None):
    original = read_functions(cache)
    here = Path(__file__).resolve().parent
    columns = ["label_seconds", "retained_with_source", "matching_original_feature", "nonzero_fill_lag"]
    if cohort != "hips":
        with ZipFile(cache / "val.zip") as archive:
            labels = pd.read_csv(archive.open("Label.txt"), sep=r"\s+", header=None, names=["epoch_time", "label"])
            labels.index = labels.epoch_time.round(-3).astype("int64") // 1000
            result = compare(original, labels, lambda: archive.open("WiFi.txt"), contexts)
        assert result == pd.read_csv(here / "published_replay.csv").iloc[0].tolist()
        print("Challenge validation", dict(zip(columns, result)), flush=True)
    if cohort == "radio":
        return
    preview_rows = []
    for path in sorted((cache / "hips").glob("U?_*.npz")):
        with np.load(path) as raw:
            seconds = (raw["ty"] + 500) // 1000
            per_second = pd.DataFrame({"sec": seconds, "activity": raw["y"]}).groupby("sec").activity
            labels = per_second.min().to_frame("label")
            labels.loc[labels.label.ne(per_second.max()), "label"] = 0
        labels["epoch_time"] = labels.index * 1000
        wifi = path.with_name(path.stem + "_wifi.txt")
        result = compare(original, labels, lambda: wifi.open("rb"), contexts, path.stem)
        preview_rows.append([path.stem, *result])
    assert len(preview_rows) == 9
    result = pd.DataFrame(preview_rows, columns=["session", *columns])
    coverage = pd.read_csv(here / "hips" / "coverage.csv")
    pd.testing.assert_series_equal(result.set_index("session").retained_with_source,
                                   coverage.set_index("session").mapped_seconds, check_names=False)
    result.to_csv(here / "hips" / "published_replay.csv", index=False)
    print("SHL Preview", result[columns].sum().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    verify(parser.parse_args().cache)
