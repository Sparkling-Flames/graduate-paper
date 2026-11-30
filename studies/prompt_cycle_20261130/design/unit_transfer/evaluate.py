"""Paired scale intervention using six unmodified UCI classifiers and the HAPT generator."""
from contextlib import redirect_stdout
from io import StringIO, BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
CYCLE = HERE.parents[1]
sys.path.insert(0, str(CYCLE / "argument"))
from score_published import ZOO, ROOT, hubconf, inputs

DATA = ROOT / "data"
SHARED = {4: 0, 5: 1, 1: 2, 2: 3, 3: 4}
CLASSES = {0: "sitting", 1: "standing", 2: "walking", 3: "upstairs", 4: "downstairs"}


def roster():
    sets = {}
    with ZipFile(DATA / "DAGHAR_standardized_v2.zip") as z:
        for split in ("train", "validation", "test"):
            d = pd.read_csv(z.open(f"standardized_view/UCI/{split}.csv"), usecols=["user", "activity code", "standard activity code"])
            sets[split] = set(d.user.astype(int))
            assert dict(d[["activity code", "standard activity code"]].drop_duplicates().values) == SHARED
    assert sets["test"] == {1, 4, 8, 9, 21, 24} and sets["validation"] == {2, 6, 27}
    assert len(sets["train"]) == 21 and not (sets["test"] | sets["validation"]) & sets["train"]
    return {u: split for split in ("test", "validation") for u in sets[split]}


def target(partition, common_only=True, write_counts=True):
    with ZipFile(DATA / "SwAV_HAR_public.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("/src/datasets/standardize_hapt.py"))
        gen = ModuleType("author_generator")
        exec(compile(z.read(name), name, "exec"), gen.__dict__)
    assert {k: gen.ACTIVITY_MAP[k] for k in SHARED} == SHARED
    with TemporaryDirectory() as tmp, ZipFile(DATA / "HAPT_source.zip") as z:
        raw = Path(tmp) / "RawData"
        raw.mkdir()
        names = dict(line.split(None, 1) for line in z.read("activity_labels.txt").decode().splitlines() if line.strip())
        assert [names[str(i)].strip() for i in range(1, 7)] == ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
        bounds = np.loadtxt(BytesIO(z.read("RawData/labels.txt")), dtype=int)
        b = bounds[np.isin(bounds[:, 1], list(partition))]
        np.savetxt(raw / "labels.txt", b, fmt="%d")
        for rec, u in np.unique(b[:, :2], axis=0):
            for s in ("acc", "gyro"):
                file = f"{s}_exp{rec:02}_user{u:02}.txt"
                (raw / file).write_bytes(z.read("RawData/" + file))
        # Pool generator splits (processing is per recording) and use source partition.
        with redirect_stdout(StringIO()):
            gen.standardize(tmp, tmp)
        d = pd.concat([pd.read_csv(Path(tmp) / f"{split}.csv") for split in ("train", "validation", "test")], ignore_index=True)
    d["source_split"] = d.subject.map(partition)
    d["window_in_person"] = d.groupby("subject").cumcount()
    d.rename(columns={"standard activity code": "truth"}, inplace=True)
    if write_counts:
        d.groupby(["source_split", "subject", "truth"]).size().rename("windows").to_csv(HERE / "all_target_counts.csv")
    if common_only:
        d = d[d.truth.isin(CLASSES)].copy()
    cols = [f"{axis}-{i}" for axis in gen.AXES for i in range(60)]
    x = torch.from_numpy(d[cols].to_numpy(np.float32)).reshape(-1, 6, 60)
    return d[["source_split", "subject", "window_in_person", "truth"]].reset_index(drop=True), x


def scores(g):
    a, b = g.pred_g == g.truth, g.pred_si == g.truth
    return {"n": len(g), "correct_g": a.sum(), "correct_si": b.sum(),
            "gain_windows": (~a & b).sum(), "loss_windows": (a & ~b).sum(),
            "accuracy_g": a.mean(), "accuracy_si": b.mean(), "gain_pp": (b.mean() - a.mean()) * 100}


def run():
    torch.set_num_threads(3)
    meta, x = target(roster())
    x_si = x.clone()
    x_si[:, :3] *= 9.80665
    assert torch.equal(x[:, 3:], x_si[:, 3:])
    source_meta, source_x = inputs()
    predictions, controls = [], []
    for name, info in hubconf.list_models(dataset="uci").items():
        model = hubconf.get_model(name, head=True)
        model.load_state_dict(torch.load(ZOO / (name + "_finetuned.ckpt"), weights_only=True, map_location="cpu")["state_dict"], strict=True)
        model.eval()
        with torch.inference_mode():
            outputs = [torch.cat([model(batch) for batch in group.split(64)]) for group in (source_x, x, x_si)]
        assert all(o.shape[1] == 6 for o in outputs)
        p_src, p_g, p_si = [o.argmax(1).numpy() for o in outputs]
        base = 100 * np.mean(p_src == source_meta.truth)
        assert abs(round(base, 1) - info["accuracy"]) < 0.11
        controls.append((name, len(p_src), base, info["accuracy"], outputs[0].shape[1]))
        predictions.append(meta.assign(model=name, pred_g=p_g, pred_si=p_si))
    d = pd.concat(predictions, ignore_index=True)
    d.to_csv(HERE / "paired_predictions.csv.gz", index=False)
    pd.DataFrame(controls, columns=["model", "source_test_n", "source_accuracy_percent", "paper_percent", "head_width"]).to_csv(HERE / "controls.csv", index=False)
    groups = ["source_split", "model"]
    def summarize(keys):
        return pd.DataFrame([dict(zip(keys, group), **scores(part)) for group, part in d.groupby(keys)])
    per_person = summarize(groups + ["subject"])
    per_person.to_csv(HERE / "by_person.csv", index=False)
    by_class = summarize(groups + ["truth"])
    by_class["meaning"] = by_class.truth.map(CLASSES)
    by_class.to_csv(HERE / "by_class.csv", index=False)
    total = summarize(groups).merge(per_person.groupby(groups)[["accuracy_g", "accuracy_si", "gain_pp"]].mean().add_prefix("person_mean_").reset_index(), on=groups)
    for data in (total, per_person, by_class):
        assert np.array_equal(data.correct_si - data.correct_g, data.gain_windows - data.loss_windows)
    total.to_csv(HERE / "scores.csv", index=False)
    print(total.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
