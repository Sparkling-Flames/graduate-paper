"""Same fixed classifiers trained only on re-sampled UCI source batches."""
from zipfile import ZipFile
import numpy as np
import pandas as pd

from run import ROOT, HERE, SEED, load_frames, predictions, write_results


def make_source():
    cols = [f"{sensor}-{axis}-{i}" for sensor in ("accel", "gyro") for axis in "xyz" for i in range(60)]
    direct = ROOT / "data/journal_expansion_source/UCI/train.csv"
    usecols = cols + ["user", "standard activity code"]
    if direct.exists():
        d = pd.read_csv(direct, usecols=usecols)
    else:
        with ZipFile(ROOT / "data/DAGHAR_standardized_v2.zip") as z:
            with z.open("standardized_view/UCI/train.csv") as f:
                d = pd.read_csv(f, usecols=usecols)
    x = d[cols].to_numpy().reshape(-1, 6, 60)
    assert len(x) == 2420
    a, w = [np.log(np.maximum(np.sqrt(np.mean(v * v, axis=(1, 2))), 1e-12)) for v in (x[:, :3], x[:, 3:])]
    rng = np.random.default_rng(SEED)
    rows, batches = [], []
    for (person, activity), indices in d.groupby(["user", "standard activity code"], sort=True).groups.items():
        idx = np.asarray(list(indices))
        for b in range(20):
            sample = rng.choice(idx, size=32, replace=True)
            record = f"UCI-user{person}-activity{activity}-resample{b:02d}"
            batches.append({"record": record, "person": person, "source_activity": activity,
                            "available_source_windows": len(idx), "unique_sampled_windows": len(np.unique(sample)),
                            "source_rows": " ".join(map(str, sample))})
            ratio, gyro = np.median(a[sample] - w[sample]), np.median(w[sample])
            for encoding, shift in (("SI", 0.), ("g", -np.log(9.80665))):
                rows.append({"record": record, "record_group": record, "domain": "UCI_source_only",
                             "person": str(person), "weight_group": str(person), "encoding": encoding,
                             "y_g": int(encoding == "g"), "ratio": ratio + shift, "gyro_log_rms": gyro})
    return pd.DataFrame(rows), pd.DataFrame(batches)


def main():
    out = HERE / "source_only_results"
    out.mkdir(parents=True, exist_ok=True)
    source, roster = make_source()
    source.to_csv(out / "training_batch_features.csv.gz", index=False)
    roster.to_csv(out / "training_batches.csv.gz", index=False)
    target = load_frames()
    pred, fits = predictions(target, source_train=source)
    write_results(target, pred, fits, out)
    print(f"Source: {source.person.nunique()} people, {len(roster)} re-sampled training batches, {len(source)} encoded inputs")


if __name__ == "__main__":
    main()
