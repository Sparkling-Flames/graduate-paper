"""Screen local frame pairs jointly, retain provenance guards and freeze development folds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from prepare import DATA


def main():
    m = pd.read_csv(OUT.parent / "source_comparison/manifest.csv")
    assert m["clip"].is_unique
    lookup = dict(zip(m["clip"], m.index))
    edges = []
    def link_groups(groups, reason):
        for _, part in groups:
            ids = list(part.index)
            edges.extend((ids[0], j, reason) for j in ids[1:])
    link_groups(m.groupby("visual_group"), "previous_visual_component")
    for row in pd.read_csv(OUT.parent / "results/review_overlap_pairs.csv").itertuples():
        edges.append((lookup[row.training_clip], lookup[row.test_clip], row.evidence))
    edges.append((lookup["rlvs/V_50.mp4"],lookup["rlvs/V_51.mp4"],"18 consecutive frames"))
    color = torch.empty((len(m),8,3,16,16),device="cuda")
    for source, part in m.groupby("dataset"):
        raw = np.load(DATA / f"{source}_rgb.npy", mmap_mode="r")
        for ids in np.array_split(part.index, 20):
            x = torch.from_numpy(raw[m.loc[ids,"index"].to_numpy()]).cuda().float()
            thumb = F.avg_pool2d(x.reshape(-1,64,64,3).permute(0,3,1,2),4)
            color[ids.to_numpy()] = thumb.reshape(-1,8,3,16,16)
    color = color.flatten(0,1)
    gray = (color*torch.tensor([.299,.587,.114],device="cuda")[None,:,None,None]).sum(1).flatten(1)
    norm = F.normalize(gray-gray.mean(1,keepdim=True),dim=1)*(gray.std(1,unbiased=False)>15)[:,None]
    for flip in (False,True):
        other = norm.reshape(-1,16,16).flip([2]).flatten(1) if flip else norm
        found = set()
        for start in range(0,len(norm),128):
            i,j = torch.where(norm[start:start+128]@other.T > .964)
            i += start
            keep = i//8 < j//8
            for u,v in zip(i[keep].split(512),j[keep].split(512)):
                b = color[v].flip([-1]) if flip else color[v]
                ok = (color[u]-b).abs().mean((1,2,3)) < 8
                found.update(zip((u[ok]//8).tolist(),(v[ok]//8).tolist()))
        edges.extend((i,j,f"candidate_frame_flip_{flip}") for i,j in sorted(found))
    # Preserve the old within-class number blocks as a second, conservative guard.
    link_groups(m.groupby(["dataset","label","block"]), "number_block")
    links = pd.DataFrame(edges, columns=["i","j","reason"])
    graph = coo_matrix((np.ones(len(edges)),(links.i,links.j)),shape=(len(m),len(m)))
    _, m["group"] = connected_components(graph,directed=False)
    held = m.split.isin(["test","new_test","reserved_old_test","conflict_or_cross_source"])
    cross = m.groupby("group").dataset.transform("nunique").gt(1)
    m["fold"] = -2
    for source in ["rlvs_full","owf"]:
        use = m.dataset.eq(source)&m.split.isin(["train","val"])&~m.group.isin(m.loc[held|cross,"group"])
        part = m[use]
        def folds(rows,n,seed):
            return StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(rows,rows.label,rows.group)
        remaining, lock = next(folds(part,5,1121206))
        m.loc[part.index[lock],"fold"] = -1
        inner = part.iloc[remaining]
        for f,(_, val) in enumerate(folds(inner,4,1121207)):
            m.loc[inner.index[val],"fold"] = f
        used=m[use]
        assert used.groupby("group").fold.nunique().max()==1 and used.groupby("fold").label.nunique().eq(2).all()
        print(source,used.groupby("fold").agg(n=("index","size"),groups=("group","nunique"),positive=("label","sum")))
    if (OUT/"manifest.csv").exists():
        previous=pd.read_csv(OUT/"manifest.csv")
        keys=["dataset","clip","index","label","group","fold","split"]
        pd.testing.assert_frame_equal(previous[keys],m[keys])
    links.assign(clip_a=m["clip"].to_numpy()[links.i],clip_b=m["clip"].to_numpy()[links.j]).to_csv(OUT/"group_edges.csv",index=False)
    m.to_csv(OUT/"manifest.csv",index=False)

if __name__=="__main__":
    main()
