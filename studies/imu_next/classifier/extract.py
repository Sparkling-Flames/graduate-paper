"""Replay the pinned 01 notebook on the fixed selected records. Keep signal features local."""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

G = 9.80665
NOTEBOOK = "Attoumi2025_feature_extraction.ipynb"


def feature_function(cache):
    cell = json.loads((cache / NOTEBOOK).read_text(encoding="utf8"))["cells"][0]
    tree = ast.parse("".join(cell["source"]))
    function, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "extract_features"]
    namespace = {"pd": pd, "np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), NOTEBOOK, "exec"), namespace)
    return namespace["extract_features"]


def stem(person, timestamp):
    return f"{person:02}_{timestamp}"


def extract(row, cache, features):
    key = stem(row.person, row.timestamp)
    folder = cache / "attoumi_raw"
    out = cache / "attoumi_features" / (key + ".npz")
    if out.is_file():
        return "cached"
    acc_path = folder / (key + "_acc.dat")
    audio_path = folder / (key + "_audio.dat")
    if not (acc_path.exists() and audio_path.exists()):
        return "pending"
    signal = pd.read_csv(acc_path, sep=" ", header=None)
    signal.columns = ["time", "X", "Y", "Z"]
    times = signal.pop("time").to_numpy()
    audio = pd.read_csv(audio_path, header=None).dropna(axis=1)
    if audio.shape[1] != 13:
        raise ValueError(f"{key}: file has {audio.shape[1]} MFCCs")
    mfcc = np.concatenate([f(audio.values, axis=0) for f in (np.mean, np.std, np.min, np.max)])
    harmonized = signal / G if row.platform == "android" else signal
    native, common, spans = [], [], []
    for start in range(0, len(signal) - 199, 200):
        end = start + 200
        base = features(signal, start, end).iloc[0]
        conv = features(harmonized, start, end).iloc[0] if row.platform == "android" else base
        native.append(base.to_numpy())
        common.append(conv.to_numpy())
        spans.append(times[end-1] - times[start])
    np.savez_compressed(out, native=np.array(native).reshape(-1, 66),
                        common=np.array(common).reshape(-1, 66), mfcc=mfcc,
                        spans=np.array(spans), raw_samples=len(signal),
                        mean_raw_magnitude=np.linalg.norm(signal, axis=1).mean())
    return "processed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    records = pd.read_csv(args.cache / "attoumi_sample.csv")
    (args.cache / "attoumi_features").mkdir(exist_ok=True)
    function = feature_function(args.cache)
    rows = list(records.to_dict(orient="records"))
    counts = Parallel(n_jobs=args.jobs)(
        delayed(extract)(SimpleNamespace(**r), args.cache, function) for r in rows
    )
    print(pd.Series(counts).value_counts().to_string())


if __name__ == "__main__":
    main()
