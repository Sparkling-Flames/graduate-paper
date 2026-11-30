"""Offline recording-level scale decisions followed by six frozen HAR heads."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDIES = ROOT / "studies"
ARG = STUDIES / "prompt_cycle_20261130/argument"
sys.path.insert(0, str(HERE.parent))
import waveform
from evaluate import source, decisions, G, METHODS
sys.path.insert(0, str(ARG))
from score_published import hubconf, ZOO
from types import ModuleType

PEOPLE = [1, 4, 8, 9, 21, 24]


def frozen_models():
    cols = [f"{s}-{a}-{i}" for s in ("accel", "gyro") for a in "xyz" for i in range(60)]
    with ZipFile(ROOT/"data/DAGHAR_standardized_v2.zip") as z:
        df = pd.read_csv(z.open("standardized_view/UCI/train.csv"), usecols=["user"] + cols)
    assert not set(PEOPLE).intersection(df.user) and len(df) == 2420
    feats = waveform.features(df[cols].to_numpy().reshape(-1, 6, 60))
    return [waveform.fit([feats], dual) for dual in (False, True)]


def choose(prefix, ref, models, encoding):
    if len(prefix) < 4800:
        for name in METHODS[:3]:
            for policy in ("forced", "selective"):
                yield name, policy, "review"
        for name in ("acc_tree", "dual_tree"):
            yield name, "forced", "review"
        return
    v = prefix[:4800].copy()
    v[:, :3] = gen._butter_highpass(v[:, :3])
    x = gen._resample(v, 50, 20).reshape(32, 60, 6).transpose(0, 2, 1)
    if encoding == "SI":
        x[:, :3] *= G
    # 'correct' is used only by the archived scorer's bookkeeping, never the choice.
    for d in decisions(x, ref, encoding, ""):
        yield d["method"], d["policy"], d["choice"]
    for dual, model in enumerate(models):
        inp = waveform.encode(waveform.features(x), dual, False)
        convert = np.median(model.predict_proba(inp)[:, 1]) > .5
        yield ("acc_tree", "dual_tree")[dual], "forced", "convert" if convert else "keep"


def signals():
    ref, _ = source()
    models = frozen_models()
    audit, meta, signals = [], [], []
    with ZipFile(ROOT/"data/HAPT_source.zip") as z:
        bounds = np.loadtxt(z.open("RawData/labels.txt"), dtype=int)
        for person in PEOPLE:
            ordinal = 0
            labels = bounds[bounds[:, 1] == person]
            for exp in sorted(set(labels[:, 0])):
                rec = f"exp{exp:02d}_user{person:02d}"
                raw = np.column_stack([np.loadtxt(BytesIO(z.read(f"RawData/{s}_{rec}.txt"))) for s in ("acc", "gyro")])
                for enc in ("g", "SI"):
                    for method, policy, choice in choose(raw[:4800], ref, models, enc):
                        audit.append((rec, person, len(raw)/50, enc, method, policy, choice))
                # Mirror the published downstream generator, preserving record identity.
                chunks, targets = [], []
                for _, _, act, start, stop in labels[labels[:, 0] == exp]:
                    part = raw[start-1:stop]
                    chunks.append(part)
                    targets.extend([gen.ACTIVITY_MAP[act]] * len(part))
                signal = np.concatenate(chunks)
                signal[:, :3] = gen._butter_highpass(signal[:, :3])
                y = gen._resample(signal, 50, 20)
                lab = np.asarray(targets)[np.linspace(0, len(targets)-1, len(y)).round().astype(int)]
                for start in range(0, len(y)-59, 60):
                    truth = np.bincount(lab[start:start+60]).argmax()
                    if truth < 5:
                        signals.append(y[start:start+60].T)
                        meta.append((rec, person, ordinal, truth))
                    ordinal += 1
    return (pd.DataFrame(audit, columns="record subject seconds encoding method policy choice".split()),
            pd.DataFrame(meta, columns="record subject window_in_person truth".split()),
            torch.tensor(np.stack(signals), dtype=torch.float32))


def summarize(df, keys):
    return df.groupby(keys).agg(windows=("truth", "size"), original_correct=("base_ok","sum"),
        final_correct=("final_ok","sum"), oracle_correct=("oracle_ok","sum"), recovered=("gain","sum"),
        spoiled=("loss","sum"), deferred_windows=("defer","sum"), correct_on_auto=("auto_ok","sum")).reset_index()


def run():
    torch.set_num_threads(3)
    audit, meta, x = signals()
    assert len(meta) == 806
    audit.to_csv(HERE/"decisions.csv", index=False)
    archive = pd.read_csv(ARG.parent/"design/unit_transfer/paired_predictions.csv.gz").query("source_split=='test'")
    tables = []
    for name in hubconf.list_models(dataset="uci"):
        net = hubconf.get_model(name, head=True)
        net.load_state_dict(torch.load(ZOO/(name+"_finetuned.ckpt"), map_location="cpu", weights_only=True)["state_dict"])
        net.eval()
        pred = meta.copy()
        inputs = x.clone()
        with torch.inference_mode():
            for col in ("g", "si", "double_si"):
                pred[col] = torch.cat([net(v).argmax(1) for v in inputs.split(64)]).numpy()
                inputs[:, :3] *= G
        keys = ["subject","window_in_person","truth"]
        checked = pred.merge(archive.query("model==@name"), on=keys, validate="one_to_one")
        assert len(checked)==806 and checked.g.equals(checked.pred_g) and checked.si.equals(checked.pred_si)
        d = pred.merge(audit, on=["record","subject"])
        original_g = d.encoding.eq("g")
        d["original"] = np.where(original_g,d.g,d.si)
        d["final"] = np.where(d.choice.eq("convert"), np.where(original_g,d.si,d.double_si), d.original)
        d["model"] = name
        tables.append(d)
    df = pd.concat(tables)
    df["defer"] = df.choice.eq("review")
    df["base_ok"] = df.original.eq(df.truth)
    df["final_ok"] = df.final.eq(df.truth)
    df["oracle_ok"] = df.si.eq(df.truth)
    df["auto_ok"] = df.final_ok & ~df.defer
    df["gain"] = ~df.base_ok & df.final_ok
    df["loss"] = df.base_ok & ~df.final_ok
    keys = ["encoding","method","policy","model"]
    total = summarize(df, keys)
    assert (total.windows==806).all() and (total.final_correct-total.original_correct==total.recovered-total.spoiled).all()
    total.to_csv(HERE/"scores.csv", index=False)
    summarize(df,keys+["subject"]).to_csv(HERE/"people.csv",index=False)
    df.to_csv(HERE/"windows.csv.gz",index=False)


if __name__ == "__main__":
    with ZipFile(ROOT/"data/SwAV_HAR_public.zip") as z:
        filename = next(n for n in z.namelist() if n.endswith("/src/datasets/standardize_hapt.py"))
        gen = ModuleType("generator")
        exec(compile(z.read(filename), filename, "exec"), gen.__dict__)
    run()
