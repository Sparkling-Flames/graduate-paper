"""Evaluate all source-selected pilot weights on the author-released OWF archive."""
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import av
import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import confusion_matrix, f1_score

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from evaluate import SOURCES, block_draws, frozen_runs, macro_from_counts, prediction_rows
from prepare import DATA, RESULTS, decode
from split import matches, thumbnails
from train import SEEDS, TEACHER_SEED, Model, predict


def target():
    records, frames = [], []
    with ZipFile(DATA / "owf.zip") as archive:
        for entry in sorted(archive.namelist()):
            if entry.endswith("/"):
                continue
            match = re.fullmatch(r"OWF-600/(fighting|no_fight)/dy_(f|nf)_(\d{4})\.mp4", entry)
            assert match and (match[1] == "fighting") == (match[2] == "f")
            number = int(match[3])
            row = dict(dataset="owf", clip=entry, label=int(match[2] == "f"),
                       number=number, block=number // 10)
            try:
                rgb, metadata = decode(archive.read(entry))
                row.update(metadata, index=len(frames), split="external_test")
                frames.append(rgb)
            except (av.FFmpegError, ValueError, KeyError) as exc:
                row.update(split="decode_failed", error=str(exc))
            records.append(row)
    manifest = pd.DataFrame(records)
    assert manifest.groupby("label").number.nunique().tolist() == [300, 300] and len(manifest) == 600
    rgb = np.stack(frames)
    old = pd.read_csv(RESULTS / "manifest.csv")
    names, grey = [], []
    for source in SOURCES:
        rows = old[old.dataset == source]
        source_rgb = np.load(DATA / f"{source}_rgb.npy", mmap_mode="r")
        grey.append(thumbnails(source_rgb)[rows["index"].to_numpy()])
        names.extend(rows["clip"])
    boundary = len(names)
    valid = manifest.split.eq("external_test")
    names.extend(manifest.loc[valid, "clip"])
    grey.append(thumbnails(rgb))
    pairs = matches(torch.cat(grey))
    edges = pd.DataFrame([(names[i], names[j], *value) for (i, j), value in pairs.items()
                          if j >= boundary], columns=["clip_a", "clip_b", "cosine", "mad", "shift", "flip"])
    edges.to_csv(OUT / "similar_pairs.csv", index=False)
    indices = np.array(list(pairs), dtype=int).reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(pairs)), indices), shape=(len(names), len(names)))
    _, groups = connected_components(graph, directed=False)
    manifest.loc[valid, "visual_group"] = groups[boundary:]
    prior = set(groups[:boundary])
    for key, g in manifest[valid].groupby("visual_group"):
        if key in prior:
            manifest.loc[g.index, "split"] = "source_overlap"
        elif g.label.nunique() > 1:
            manifest.loc[g.index, "split"] = "label_conflict"
        else:
            manifest.loc[g.index[1:], "split"] = "near_copy"
    manifest.to_csv(OUT / "manifest.csv", index=False)
    part = manifest[manifest.split == "external_test"].reset_index(drop=True)
    assert part.visual_group.is_unique and part["clip"].is_unique and part.label.nunique() == 2
    return part, torch.from_numpy(rgb[part["index"].to_numpy(dtype=int)]).cuda()


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    runs = frozen_runs()
    part, frames = target()
    labels = part.label.to_numpy()
    blocks, draws = block_draws(part)
    predictions, scores, contrasts, changes = [], [], [], []
    values, samples, guesses = {}, {}, {}
    for source, method, seed, folder, done, _ in runs:
        model = Model(done["width"]).to(device="cuda", memory_format=torch.channels_last_3d)
        weight = folder / "best.pt"
        model.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
        logits = predict(model, frames)
        epoch = done["selected_epoch"]
        rows = prediction_rows(part, source, method, seed, "best", epoch, logits)
        predictions.append(rows)
        y = rows.prediction.to_numpy()
        key = source, method, seed
        guesses[key] = y
        tn, fp, fn, tp = confusion_matrix(labels, y, labels=[0, 1]).ravel()
        counts = np.bincount(4*blocks + 2*labels + y, minlength=4*draws.shape[1]).reshape(-1, 4)
        values[key] = 100 * f1_score(labels, y, average="macro")
        np.testing.assert_allclose(values[key], 100 * macro_from_counts(counts.sum(axis=0)))
        samples[key] = 100 * macro_from_counts(draws @ counts)
        scores.append(dict(source=source, method=method, seed=seed, epoch=epoch,
                           weight=weight.relative_to(OUT.parent).as_posix(), clips=len(y),
                           macro_f1_pct=values[key], tn=tn, fp=fp, fn=fn, tp=tp))
    for source in SOURCES:
        for method, base in [("kd", "ls"), ("kd", "ce"), ("teacher", "ls")]:
            deltas, resamples = [], []
            for seed in SEEDS:
                key = source, method, TEACHER_SEED if method == "teacher" else seed
                ref = source, base, seed
                deltas.append(values[key] - values[ref])
                resamples.append(samples[key] - samples[ref])
                gain = (guesses[key] == labels).astype(int) - (guesses[ref] == labels)
                changes.append(part[["clip", "label"]].assign(source=source, method=method, baseline=base,
                                                             student_seed=seed, correctness_change=gain))
            low, high = np.quantile(np.mean(resamples, axis=0), [.025, .975])
            contrasts.append(dict(source=source, method=method, baseline=base,
                                  **{f"delta_{s}": d for s, d in zip(SEEDS, deltas)},
                                  mean_pp=np.mean(deltas), low95_pp=low, high95_pp=high))
    all_predictions = pd.concat(predictions)
    assert len(all_predictions) == 20 * len(part)
    for name, table in [("predictions", all_predictions), ("scores", pd.DataFrame(scores)),
                        ("contrasts", pd.DataFrame(contrasts)), ("paired_changes", pd.concat(changes))]:
        table.to_csv(OUT / f"{name}.csv", index=False)
    print(pd.DataFrame(scores).groupby(["source", "method"]).macro_f1_pct.mean())
    print(pd.DataFrame(contrasts).to_string(index=False))


if __name__ == "__main__":
    main()
