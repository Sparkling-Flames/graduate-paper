"""Prepare the expanded source and fixed targets without changing pilot artifacts."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import av
import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from prepare import DATA, RESULTS, decode, entries
from split import thumbnails, matches


def decode_rows(source, rows, previous):
    frames = np.zeros((len(rows), 8, 64, 64, 3), dtype=np.uint8)
    cached = np.load(DATA / "rlvs_rgb.npy", mmap_mode="r")
    with ZipFile(DATA / f"{source}.zip") as archive:
        def one(item):
            i, row = item
            clip = row["clip"]
            row["index"] = i
            if source == "rlvs" and clip in previous.index:
                prior = previous.loc[clip]
                assert prior.label == row["label"] and prior.bytes == row["bytes"]
                frames[i] = cached[int(prior["index"])]
                row.update({k: prior[k] for k in ("decoded_frames", "width", "height", "frame_indices")})
            else:
                try:
                    frames[i], info = decode(archive.read(row["entry"]))
                    row.update(info)
                except (av.FFmpegError, ValueError, KeyError) as exc:
                    row.update(split="decode_failed", error=str(exc))
        with ThreadPoolExecutor(max_workers=5) as workers:
            list(workers.map(one, enumerate(rows)))
    np.save(DATA / ("rlvs_full_rgb.npy" if source == "rlvs" else "owf_rgb.npy"), frames)
    return pd.DataFrame(rows), thumbnails(frames)


def main():
    old = pd.read_csv(RESULTS / "manifest.csv").set_index("clip")
    prior = old[old.dataset == "rlvs"]
    with ZipFile(DATA / "rlvs.zip") as archive:
        records = entries(archive, "rlvs")
    assert len(records) == 2000 and set(prior.index) <= {r["clip"] for r in records}
    used = prior[prior.split.isin(["train", "val", "test"])]
    allocations = used.groupby(["label", "block"]).split.first().to_dict()
    rng = np.random.default_rng(1121203)
    for label in (0, 1):
        unseen = sorted(set(range(100)) - set(prior[prior.label == label].block))
        assert len(unseen) == 31
        for i, block in enumerate(rng.permutation(unseen)):
            allocations[label, block] = "new_test" if i < 10 else "val" if i < 15 else "train"
    for row in records:
        block = (row["number"] - 1) // 10
        old_split = prior.at[row["clip"], "split"] if row["clip"] in prior.index else "new"
        row.update(dataset="rlvs_full", prior_split=old_split, block=block,
                   split=allocations.get((row["label"], block), "unused_old_block"))
        if old_split not in ("new", "train", "val", "test"):
            row["split"] = "prior_excluded"
        if row["split"] == "test":
            row["split"] = "reserved_old_test"
    r, rt = decode_rows("rlvs", records, prior)
    owf = pd.read_csv(OUT.parent / "owf_external/manifest.csv")
    o, ot = decode_rows("owf", [dict(dataset="owf", clip=x.clip, entry=x.clip, label=x.label,
                block=x.block, split=x.split) for x in owf.itertuples()], prior)
    h = old[old.dataset == "hockey"].reset_index()
    ht = thumbnails(np.load(DATA / "hockey_rgb.npy", mmap_mode="r"))[h["index"].to_numpy()]
    m = pd.concat([r, o, h], ignore_index=True)
    valid = m.index[m.split != "decode_failed"].to_numpy()
    pairs = matches(torch.cat([rt, ot, ht])[valid])
    edges = np.array(list(pairs), dtype=int).reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(pairs)), edges), shape=(len(valid), len(valid)))
    _, groups = connected_components(graph, directed=False)
    m["visual_group"] = -1
    m.loc[valid, "visual_group"] = groups
    pd.DataFrame([(m.at[valid[i],"clip"],m.at[valid[j],"clip"],*v) for (i,j),v in pairs.items()],
                 columns=["clip_a","clip_b","cosine","mad","shift","flip"]).to_csv(OUT/"similar_pairs.csv",index=False)
    for _, group in m.loc[valid].groupby("visual_group"):
        if group.dataset.nunique() > 1 or group.label.nunique() > 1:
            m.loc[group.index, "split"] = "conflict_or_cross_source"
        elif len(group) > 1 and group.dataset.iloc[0] == "rlvs_full":
            prior_rows = group[group.prior_split != "new"]
            candidates = prior_rows if len(prior_rows) else group
            keep = candidates.sort_values("split", key=lambda col: col.eq("prior_excluded")).index[0]
            m.loc[group.index.difference([keep]), "split"] = "near_copy"
    src = m[m.dataset == "rlvs_full"]
    active = src[src.split.isin(["train","val","new_test"])]
    test = active[active.split == "new_test"]
    assert active.visual_group.is_unique and active.groupby(["label","block"]).split.nunique().eq(1).all()
    assert test.prior_split.eq("new").all() and set(zip(test.label,test.block)).isdisjoint(zip(prior.label,prior.block))
    assert set(zip(test.label,test.block)).isdisjoint(zip(used.label,used.block))
    m.drop(columns=["crc"],errors="ignore").to_csv(OUT/"manifest.csv",index=False)
    print(active.groupby(["split","label"]).size(),flush=True)


if __name__ == "__main__":
    main()
