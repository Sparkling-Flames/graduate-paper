"""Identify near-repeated clip content and assign whole filename blocks to partitions."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from prepare import DATA, RESULTS

DATASETS = ("hockey", "rlvs")


def thumbnails(frames):
    result = []
    for start in range(0, len(frames), 128):
        x = torch.from_numpy(np.array(frames[start:start+128])).cuda().float()
        grey = x[..., 0]*0.299 + x[..., 1]*0.587 + x[..., 2]*0.114
        result.append(F.avg_pool2d(grey, 4).flatten(2).cpu())
    return torch.cat(result)


def matches(raw):
    flat = raw.cuda()
    std = flat.std(dim=-1, unbiased=False)
    pairs = {}
    for flipped in (False, True):
        other = flat.unflatten(-1, (16, 16)).flip(-1).flatten(-2) if flipped else flat
        x = F.normalize(flat-flat.mean(-1, keepdim=True), dim=-1)
        y = F.normalize(other-other.mean(-1, keepdim=True), dim=-1)
        for shift in range(-2, 3):
            t = 8 - abs(shift)
            a, b = max(0, shift), max(0, -shift)
            left, right = x[:, a:a+t].flatten(1), y[:, b:b+t].flatten(1)
            for first in range(0, len(raw), 192):
                sim = (left[first:first+192] @ right.T) / t
                row, col = torch.where(sim >= .985)
                for u,v in zip(row.tolist(), col.tolist()):
                    i,j = first+u,v
                    if i >= j or (i,j) in pairs:
                        continue
                    useful = ((std[i,a:a+t] > 6) & (std[j,b:b+t] > 6)).sum()
                    mad = (flat[i,a:a+t]-other[j,b:b+t]).abs().mean().item()
                    if useful.item() >= 6 and mad <= 8:
                        pairs[i,j] = (round(sim[u,v].item(),6),round(mad,4),shift,flipped)
    return pairs


def main(sources=DATASETS, out=RESULTS):
    rows, grey = [], []
    for source in sources:
        df = pd.read_csv(RESULTS / f"{source}_clips.csv")
        df = df[df.status == "decoded"].copy()
        frames = np.load(DATA / f"{source}_rgb.npy", mmap_mode="r")
        # Keep the sparse decoder indices when a file was unusable.
        thumbs = thumbnails(frames)
        grey.append(thumbs[df["index"].to_numpy()])
        rows.append(df)
    all_clips = pd.concat(rows, ignore_index=True)
    pairs = matches(torch.cat(grey))
    parent = list(range(len(all_clips)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    details = []
    for (i,j),(cos,mad,shift,flip) in pairs.items():
        parent[root(j)] = root(i)
        details.append((all_clips.at[i,"clip"],all_clips.at[j,"clip"],cos,mad,shift,flip))
    pd.DataFrame(details,columns=["clip_a","clip_b","cosine","mad_0_255","shift","flip"]).to_csv(
        out / "similar_pairs.csv", index=False)
    all_clips["visual_group"] = [root(i) for i in range(len(all_clips))]
    all_clips["split"] = "unassigned"
    for _, group in all_clips.groupby("visual_group"):
        if group.dataset.nunique() > 1 or group.label.nunique() > 1:
            all_clips.loc[group.index,"split"] = "ambiguous_or_cross_source"
        else:
            all_clips.loc[group.index[1:],"split"] = "near_copy"
    all_clips["block"] = (all_clips.number - 1) // 10
    rng = np.random.default_rng(1122026)
    for _, group in all_clips[all_clips.split == "unassigned"].groupby(["dataset","label"]):
        blocks = rng.permutation(np.sort(group.block.unique()))
        k = int(np.floor(.15 * len(blocks) + .5))
        for purpose, subset in [("test",blocks[:k]),("val",blocks[k:2*k]),("train",blocks[2*k:])]:
            all_clips.loc[group[group.block.isin(subset)].index,"split"] = purpose
    keep = all_clips[all_clips.split.isin(["train","val","test"])]
    assert keep.visual_group.is_unique and keep["clip"].is_unique
    assert keep.groupby(["dataset","label","block"]).split.nunique().max() == 1
    assert len(keep.groupby(["dataset","label","split"])) == 6 * len(sources)
    all_clips.to_csv(out / "manifest.csv", index=False)
    print(all_clips.groupby(["dataset","split","label"]).size().unstack(fill_value=0))
    print("similar pairs", len(details), flush=True)


if __name__ == "__main__":
    main()
