"""Compare the two previously identified XD intervals against disjoint same-clip windows."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
import csv
import json

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = HERE.parents[1] / "deep_review_20261202/video/xd_manifest_time_overlap.json"
VISUAL = "https://huggingface.co/datasets/jherng/xd-violence/resolve/8eba22ca666b5061cf4f3e1b1907c05af520dc07/data/"
AUDIO = "https://huggingface.co/datasets/Alkemi/xd-violence-small/resolve/eb4ee4cdc3c1563101f126a15543d2466b0b583e/vggish-features/"


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "XD temporal audit"}), timeout=45) as response:
        data = response.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError("Unexpected payload size: " + url)
    return data


def features(url):
    x = np.load(BytesIO(fetch(url)), allow_pickle=False)
    assert np.isfinite(x).all()
    return x


def align(train, test, seconds, duration):
    assert train.shape[1:] == test.shape[1:] == (5, 2048)
    n = round(seconds * len(test) / duration)
    nominal = len(test) - n
    # Disjoint even from a candidate shifted one visual step earlier.
    negative = np.arange(nominal - n)
    assert len(negative) and n > 0
    train_unit = train[:n] / np.linalg.norm(train[:n], axis=2, keepdims=True)
    test_unit = test / np.linalg.norm(test, axis=2, keepdims=True)
    scores = np.stack([(train_unit * test_unit[k:k+n]).sum(2).mean(0)
                       for k in range(nominal + 1)])
    scores = np.column_stack([scores, scores.mean(1)])
    rows = []
    for crop, column in enumerate(scores.T):
        control = column[negative]
        rows.append(dict(crop=crop if crop < 5 else "mean", train_steps=len(train),
                         test_steps=len(test), sequence_steps=n, nominal=nominal,
                         best=int(column.argmax()), nominal_score=float(column[nominal]),
                         best_score=float(column.max()), disjoint_starts=len(control),
                         disjoint_median=float(np.median(control)),
                         disjoint_p95=float(np.percentile(control, 95)),
                         disjoint_max=float(control.max())))
    return rows


def main():
    pairs = json.loads(PAIRS.read_text(encoding="utf8"))["overlaps"]
    indices = {}
    for split in ("train", "test"):
        listing = fetch(VISUAL + split + "_list.txt").decode().splitlines()
        names = [row.split()[0].removesuffix(".mp4") for row in listing]
        indices[split] = {name.split("/")[-1]: name for name in names}
    annotations = {}
    for line in fetch("https://roc-ng.github.io/XD-Violence/images/annotations.txt").decode().splitlines():
        name, *bounds = line.split()
        annotations[name] = list(map(int, bounds))
    jobs = [(split, pair[split]) for pair in pairs for split in ("train", "test")]
    urls = [VISUAL + "i3d_rgb/" + quote(indices[split][key], safe="/") + ".npy" for split, key in jobs]
    with ThreadPoolExecutor(4) as pool:
        loaded = dict(zip(jobs, pool.map(features, urls)))
    results, label_rows = [], []
    for pair in pairs:
        train_id, test_id = pair["train"], pair["test"]
        name = test_id.split("__#")[0]
        rows = align(loaded["train", train_id], loaded["test", test_id],
                     pair["overlap_seconds"], pair["test_duration"])
        results.extend(dict(source=name, **row) for row in rows)
        label_rows.append(dict(source=name, train_id=train_id, test_id=test_id,
                               test_positive_frame_bounds=annotations.get(test_id, [])))
    # This small mirror lists only the first candidate's test audio among the four IDs.
    test_name = pairs[0]["test"]
    available = features(AUDIO + "test/" + quote(test_name, safe="") + "__vggish.npy")
    label_rows[0]["small_mirror_test_audio_shape"] = list(available.shape)
    with (HERE / "alignment.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    (HERE / "labels.json").write_text(json.dumps(label_rows, indent=2) + "\n", encoding="utf8")
    for row in results:
        if row["crop"] == "mean":
            print(row)
    print(label_rows)


if __name__ == "__main__":
    main()

