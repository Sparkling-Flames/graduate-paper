"""Compare two physical input conventions using a frozen classifier's source statistics."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
CYCLE = HERE.parents[1]
sys.path.insert(0, str(CYCLE / "design/unit_transfer"))
from evaluate import DATA, ZOO, hubconf, roster, target
from relative import relative_loss

G = 9.80665
CHANNELS = [f"{s}-{axis}-{i}" for s in ("accel", "gyro") for axis in "xyz" for i in range(60)]
EXTERNAL = ["MotionSense", "RealWorld_waist", "RealWorld_thigh", "KuHar", "WISDM"]


def official(domain, split="test"):
    with ZipFile(DATA / "DAGHAR_standardized_v2.zip") as archive:
        with archive.open(f"standardized_view/{domain}/{split}.csv") as f:
            frame = pd.read_csv(f, usecols=CHANNELS + ["user", "standard activity code"])
    meta = frame.rename(columns={"user": "subject", "standard activity code": "truth"})
    return meta[["subject", "truth"]], torch.from_numpy(frame[CHANNELS].to_numpy(np.float32)).reshape(-1, 6, 60)


def energy(x):
    return x[:, :3].square().mean(dim=(1, 2)).sqrt().median().item()


def classifier():
    name = "diet_resnetse5_uci"
    model = hubconf.get_model(name, head=True)
    state = torch.load(ZOO / (name + "_finetuned.ckpt"), weights_only=True, map_location="cpu")
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()
    layer = next(m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                 and m.running_var is not None)
    return model, layer


def features_by_scale(model, layer, x):
    # Keep sufficient statistics per window. Choosing a convention uses only calibration rows.
    means, squares, probabilities = [], [], []
    def capture(_, inputs):
        v = inputs[0].flatten(start_dim=2)
        means.append(v.mean(2))
        squares.append(v.square().mean(2))
    hook = layer.register_forward_pre_hook(capture)
    try:
        for batch in x.split(64):
            probabilities.append(model(batch).softmax(1))
    finally:
        hook.remove()
    p = torch.cat(probabilities)
    return torch.cat(means), torch.cat(squares), -(p * p.clamp_min(1e-12).log()).sum(1), p.argmax(1)


def run():
    torch.set_num_threads(3)
    model, layer = classifier()
    mu, sd = layer.running_mean, (layer.running_var + 1e-5).sqrt()
    _, source_x = official("UCI", "train")
    reference = energy(source_x)
    output, choices, split_rows = [], [], []
    for domain in ["HAPT", *EXTERNAL]:
        if domain == "HAPT":
            meta, native = target(roster(), common_only=False, write_counts=False)
            test_rows = np.flatnonzero(meta.source_split == "test")
            validation_rows = np.flatnonzero(meta.source_split == "validation")
            conditions = [("native_g", 1, G)]
        else:
            meta, native = official(domain)
            valid_meta, valid_x = official(domain, "validation")
            assert set(meta.subject).isdisjoint(valid_meta.subject)
            test_rows = np.arange(len(meta))
            validation_rows = np.arange(len(valid_meta)) + len(meta)
            meta = pd.concat([meta, valid_meta], ignore_index=True)
            native = torch.cat([native, valid_x])
            conditions = [("native_SI", 1, 1), ("artificial_g", 1/G, G)]
        split_plan = []
        for user, rows in meta.iloc[test_rows].groupby("subject", sort=True).groups.items():
            rows = np.array(rows, dtype=int)
            if len(rows) > 32:
                for batch_type in ("random32", "first32"):
                    indices = rows[:32] if batch_type == "first32" else np.random.default_rng(271).choice(rows,32,replace=False)
                    split_plan.append((user,batch_type,indices,np.setdiff1d(rows,indices)))
        release_indices = np.random.default_rng(271).choice(validation_rows,32,replace=False)
        split_plan.append(("all_test","release32",release_indices,test_rows))
        for condition, initial, correct in conditions:
            candidates = {}
            for scale in (1, G):
                x = native.clone()
                x[:, :3] *= initial * scale
                candidates[scale] = (features_by_scale(model, layer, x), x)
            for user,batch_type,indices,remaining in split_plan:
                split_rows.extend((domain,condition,str(user),batch_type,int(i)) for i in indices)
                evaluation = remaining[meta.truth.iloc[remaining].isin(range(5)).values]
                if not len(evaluation):
                    raise ValueError(f"No eligible test row for {domain}/{user}")
                loss = {}
                hits = {}
                for scale, ((m, sq, ent, predictions), x) in candidates.items():
                    mean = m[indices].mean(0)
                    std = ((sq[indices].mean(0) - mean.square()).clamp_min(0) + 1e-5).sqrt()
                    loss[scale] = {
                        "BN": (((mean - mu).abs() / sd).mean() + (std.log() - sd.log()).abs().mean()).item(),
                        "entropy": ent[indices].mean().item(),
                        "source_RMS": abs(np.log(max(energy(x[indices]), 1e-12) / reference)),
                        "relative_BN": relative_loss(std, sd).item(),
                    }
                    hits[scale] = int(np.sum(predictions[evaluation].numpy() == meta.truth.iloc[evaluation].values))
                    choices.append((domain,condition,str(user),batch_type,scale,*loss[scale].values(),hits[scale],len(evaluation)))
                decisions = {k:min(loss, key=lambda s:loss[s][k]) for k in loss[1]}
                decisions.update(as_received=1, documented=correct)
                for method, decision in decisions.items():
                    output.append((domain,condition,str(user),batch_type,method,decision,correct,
                                   decision==correct,hits[decision],len(evaluation)))
    columns = ["domain","condition","person","batch","method","choice","physical","unit_correct","hits","n"]
    d = pd.DataFrame(output,columns=columns)
    d.to_csv(HERE/"decisions.csv",index=False)
    pd.DataFrame(choices,columns=["domain","condition","person","batch","candidate","bn_loss","entropy","rms_loss","relative_bn_loss","hits","n"]).to_csv(HERE/"candidate_scores.csv",index=False)
    pd.DataFrame(split_rows,columns=["domain","condition","person","batch","row"]).to_csv(HERE/"calibration_rows.csv.gz",index=False)
    summary = d.groupby(["domain","condition","batch","method"]).agg(people=("person","size"),right_unit=("unit_correct","sum"),
                                                                  hits=("hits","sum"),windows=("n","sum")).reset_index()
    summary.to_csv(HERE/"summary.csv",index=False)
    print("Source RMS",reference)
    print(summary.query("batch == 'random32' and method == 'BN'").to_string(index=False))


if __name__ == "__main__":
    with torch.inference_mode():
        run()
