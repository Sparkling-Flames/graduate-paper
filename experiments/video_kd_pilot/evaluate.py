"""Evaluate frozen models on both video sources; F1 fields ending in pct/pp use 0–100 units.

The bootstrap conditions on the fitted seeds, dataset, test labels and split. A resampled
unit is a within-class filename-number block, a proxy for adjacent clips, not a known
game, uploader, participant or recording. All paired methods use the same block draws.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from prepare import DATA, RESULTS
from train import EPOCHS, SEEDS, TEACHER_SEED, Model, f1_nll, predict

SOURCES = ("hockey", "rlvs")
KEY = ["source", "target", "method", "seed", "checkpoint", "view"]
MID, LATE = slice(10, 15), slice(25, 30)
BOOTSTRAPS, BOOT_SEED = 2000, 1122026


def frozen_runs():
    designs = [("teacher", TEACHER_SEED)] + [(m, s) for s in SEEDS for m in ("ce", "ls", "kd")]
    plans = [(source, method, seed, RESULTS / source / f"{method}_{seed}")
             for source in SOURCES for method, seed in designs]
    missing = [str(folder.relative_to(RESULTS)) for *_, folder in plans if not (folder / "done.json").is_file()]
    if missing:
        raise SystemExit("Evaluation waits for all 20 completed fits. Pending: " + ", ".join(missing))
    runs = []
    for source, method, seed, folder in plans:
        done = json.loads((folder / "done.json").read_text(encoding="utf-8"))
        width = 24 if method == "teacher" else 8
        assert (done["method"], done["seed"], done["width"], done["epochs"]) == (method, seed, width, EPOCHS)
        curve = pd.read_csv(folder / "curves.csv", float_precision="round_trip")
        assert curve.epoch.tolist() == list(range(1, EPOCHS + 1))
        best = curve.sort_values(["val_f1", "val_nll", "epoch"], ascending=[False, True, True]).iloc[0]
        assert int(best.epoch) == done["selected_epoch"]
        np.testing.assert_allclose([best.val_f1, best.val_nll], [done["val_f1"], done["val_nll"]])
        runs.append((source, method, seed, folder, done, curve))
    return runs


def load_partitions():
    manifest = pd.read_csv(RESULTS / "manifest.csv")
    keep = manifest[manifest.split.isin(["train", "val", "test"])]
    assert keep["clip"].is_unique and keep.visual_group.is_unique and set(keep.dataset) == set(SOURCES)
    assert keep.groupby(["dataset", "label", "block"]).split.nunique().eq(1).all()
    assert not keep.duplicated(["dataset", "index"]).any()
    frames, rows = {}, {}
    for source in SOURCES:
        members = keep[keep.dataset == source]
        used = members[members.split.isin(["train", "val"])]
        recorded = json.loads((RESULTS / source / "training_membership.json").read_text(encoding="utf-8"))
        assert used[["split", "clip", "index", "label"]].to_dict(orient="records") == recorded
        rgb = np.load(DATA / f"{source}_rgb.npy", mmap_mode="r")
        for split in ("train", "val", "test"):
            part = members[members.split == split].reset_index(drop=True)
            assert set(part.label) == {0, 1} and (part.decoded_frames > 0).all()
            rows[source, split] = part
            if split != "train":
                frames[source, split] = torch.from_numpy(rgb[part["index"].to_numpy()]).cuda()
    return rows, frames


def prediction_rows(part, source, method, seed, checkpoint, epoch, logits, view="normal"):
    assert len(logits) == len(part) and logits.shape[1] == 2 and torch.isfinite(logits).all()
    y = torch.from_numpy(part.label.to_numpy(dtype=np.int64))
    return part[["dataset", "clip", "label", "block"]].rename(columns={"dataset": "target"}).assign(
        source=source, method=method, seed=seed, checkpoint=checkpoint, epoch=epoch, view=view,
        p_positive=logits.double().softmax(1)[:, 1].numpy(), prediction=logits.argmax(1).numpy(),
        clip_nll=F.cross_entropy(logits.double(), y, reduction="none").numpy())


def metadata_features(rows):
    return np.column_stack((rows.width, rows.height, rows.width / rows.height, rows.decoded_frames))


def collect(runs, rows, frames):
    predictions, diagnostics = [], []
    for source, method, seed, folder, done, curve in runs:
        val = rows[source, "val"]
        assert (done["train_clips"], done["val_clips"]) == (len(rows[source, "train"]), len(val))
        model = Model(done["width"]).to(device="cuda", memory_format=torch.channels_last_3d)
        assert sum(p.numel() for p in model.parameters()) == done["parameters"]
        for version, epoch in (("best", done["selected_epoch"]), ("last", EPOCHS)):
            state = torch.load(folder / f"{version}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            observed = f1_nll(predict(model, frames[source, "val"]), torch.tensor(val.label.to_numpy(), dtype=torch.long))
            expected = curve.iloc[epoch-1][["val_f1", "val_nll"]].to_numpy(dtype=float)
            np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-6)
            for target in SOURCES:
                x, part = frames[target, "test"], rows[target, "test"]
                predictions.append(prediction_rows(part, source, method, seed, version, epoch, predict(model, x)))
                if method == "ce" and version == "best":
                    frozen = x[:, 4:5].expand_as(x).contiguous()
                    predictions.append(prediction_rows(part, source, method, seed, version, epoch,
                                                       predict(model, frozen), view="center_frame_x8"))
        diagnostics.append(dict(**curve_record(source, method, seed, done["selected_epoch"], curve),
                                parameters=done["parameters"], train_clips=done["train_clips"],
                                val_clips=done["val_clips"], training_seconds=done["seconds"]))

    for source in SOURCES:
        train = rows[source, "train"]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        clf.fit(metadata_features(train), train.label)
        assert clf.classes_.tolist() == [0, 1]
        for target in SOURCES:
            part = rows[target, "test"]
            log_odds = clf.decision_function(metadata_features(part))
            logits = torch.from_numpy(np.column_stack((np.zeros_like(log_odds), log_odds)))
            predictions.append(prediction_rows(part, source, "metadata", -1, "fit", 0, logits))
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(diagnostics)


def curve_record(source, method, seed, selected_epoch, curve):
    row = dict(source=source, method=method, seed=seed, selected_epoch=selected_epoch)
    for metric in ("train_f1", "val_f1", "train_nll", "val_nll"):
        mid, late = curve[metric].iloc[MID].mean(), curve[metric].iloc[LATE].mean()
        if metric.endswith("f1"):
            row[f"{metric}_11_15_pct"] = 100 * mid
            row[f"{metric}_26_30_pct"] = 100 * late
            row[f"{metric}_change_pp"] = 100 * (late - mid)
        else:
            row[f"{metric}_11_15"] = mid
            row[f"{metric}_26_30"] = late
            row[f"{metric}_change"] = late - mid
    row["train_nll_down_val_nll_up"] = row["train_nll_change"] < 0 < row["val_nll_change"]
    return row


def score_predictions(predictions, rows):
    result = []
    for key, g in predictions.groupby(KEY, sort=False):
        info = dict(zip(KEY, key))
        labels, preds = g.label.to_numpy(), g.prediction.to_numpy()
        assert g["clip"].tolist() == rows[info["target"], "test"]["clip"].tolist() and g["clip"].is_unique
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        macro_f1 = f1_score(labels, preds, labels=[0, 1], average="macro", zero_division=0)
        np.testing.assert_allclose(macro_f1, macro_from_counts([tn, fp, fn, tp]))
        result.append(dict(**info, epoch=int(g.epoch.iloc[0]), n_clips=len(g),
            n_blocks=len(g[["label", "block"]].drop_duplicates()),
            tn=tn, fp=fp, fn=fn, tp=tp, accuracy_pct=100*(tn+tp)/len(g),
            balanced_accuracy_pct=50*(tn/(tn+fp) + tp/(tp+fn)), macro_f1_pct=100*macro_f1,
            nll=g.clip_nll.mean()))
    scores = pd.DataFrame(result)
    assert (scores["view"] == "center_frame_x8").sum() == 12
    assert (scores["view"] == "normal").sum() == 84  # 20 models x 2 checkpoints x 2 targets + 4 metadata tests
    return scores


def macro_from_counts(counts):
    tn, fp, fn, tp = np.asarray(counts).T
    # Stratification keeps both true classes in every bootstrap replicate.
    return tn / (2*tn + fp + fn) + tp / (2*tp + fp + fn)


def block_draws(part):
    ids = pd.MultiIndex.from_frame(part[["label", "block"]])
    blocks, unique = pd.factorize(ids, sort=True)
    strata = unique.get_level_values(0).to_numpy()
    weights = np.zeros((BOOTSTRAPS, len(unique)), dtype=np.int64)
    rng = np.random.default_rng(BOOT_SEED)
    for label in (0, 1):
        count = (strata == label).sum()
        weights[:, strata == label] = rng.multinomial(count, np.full(count, 1/count), size=BOOTSTRAPS)
    return blocks, weights


def paired_results(predictions, rows):
    paired, intervals = [], []
    students = predictions[(predictions["view"] == "normal") & predictions.method.isin(["ce", "ls", "kd"])]
    for target in SOURCES:
        part = rows[target, "test"]
        labels = part.label.to_numpy()
        blocks, weights = block_draws(part)
        for (source, version), group in students[students.target == target].groupby(["source", "checkpoint"]):
            point, bootstrap = {}, {}
            for (seed, method), sub in group.groupby(["seed", "method"]):
                assert sub["clip"].tolist() == part["clip"].tolist()
                index = 4*blocks + 2*labels + sub.prediction.to_numpy()
                counts = np.bincount(index, minlength=4*weights.shape[1]).reshape(-1, 4)
                point[seed, method] = macro_from_counts(counts.sum(0))
                bootstrap[seed, method] = macro_from_counts(weights @ counts)
            for baseline in ("ce", "ls"):
                info = dict(source=source, target=target, checkpoint=version, comparison=f"kd_minus_{baseline}")
                gains = [100*(point[s, "kd"]-point[s, baseline]) for s in SEEDS]
                for s, delta in zip(SEEDS, gains):
                    paired.append(dict(**info, seed=s, delta_pp=delta))
                sampled = 100*np.mean([bootstrap[s, "kd"]-bootstrap[s, baseline] for s in SEEDS], axis=0)
                low, high = np.quantile(sampled, [.025,.975])
                positive = int(np.sum(np.array(gains) > 0))
                intervals.append(dict(**info, mean_pp=np.mean(gains), low95_pp=low, high95_pp=high,
                    seeds_positive=positive, meets_2pp_and_all_positive=np.mean(gains)>=2 and positive==len(SEEDS),
                    test_clips=len(part), test_class_blocks=weights.shape[1], draws=BOOTSTRAPS))
    return pd.DataFrame(paired), pd.DataFrame(intervals)


def main():
    runs = frozen_runs()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    rows, frames = load_partitions()
    predictions, diagnostics = collect(runs, rows, frames)
    scores = score_predictions(predictions, rows)
    normal = scores[scores["view"] == "normal"]
    summary = normal.groupby(["source", "target", "method", "checkpoint"], as_index=False).agg(
        n_models=("seed", "size"), test_clips=("n_clips", "first"), test_class_blocks=("n_blocks", "first"),
        macro_f1_pct=("macro_f1_pct", "mean"), seed_sd_pp=("macro_f1_pct", "std"),
        accuracy_pct=("accuracy_pct", "mean"), balanced_accuracy_pct=("balanced_accuracy_pct", "mean"),
        nll=("nll", "mean"))
    paired, intervals = paired_results(predictions, rows)

    own = normal[(normal.source == normal.target) & (normal.method != "metadata")]
    selected = own.pivot(index=["source","method","seed"], columns="checkpoint", values="macro_f1_pct")
    selected = selected.rename(columns={"best":"test_best_pct", "last":"test_last_pct"})
    diagnostics = diagnostics.merge(selected.reset_index(), on=["source","method","seed"], validate="one_to_one")
    diagnostics["test_last_minus_best_pp"] = diagnostics.test_last_pct - diagnostics.test_best_pct
    static = scores[(scores.method == "ce") & (scores.checkpoint == "best")].pivot(
        index=["source","target","seed"], columns="view", values="macro_f1_pct").reset_index()
    static = static.rename(columns={"normal":"normal_f1_pct", "center_frame_x8":"center_f1_pct"})
    static["center_minus_normal_pp"] = static.center_f1_pct - static.normal_f1_pct
    outputs = dict(test_predictions=predictions, test_scores=scores, test_summary=summary,
                   paired=paired, paired_intervals=intervals, overfit=diagnostics, static_probe=static)
    for name, frame in outputs.items():
        dest = RESULTS / f"{name}.csv"
        pending = dest.with_suffix(".tmp")
        frame.to_csv(pending, index=False)
        pending.replace(dest)
    print(summary[summary.checkpoint.isin(["best","fit"])].to_string(index=False))
    print(intervals[(intervals.checkpoint == "best") & (intervals.comparison == "kd_minus_ls")].to_string(index=False))


if __name__ == "__main__":
    main()
