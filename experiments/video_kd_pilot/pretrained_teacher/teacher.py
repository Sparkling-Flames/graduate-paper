"""Fit four RLVS heads on frozen Kinetics video features and audit development errors."""
import io
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import av
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torchvision.models.video import r3d_18

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "epoch_threshold_review"))
from extend import OUT, DATA, HERE as OLD, SEEDS


def features(rows, archive_name="rlvs.zip", pixels=None):
    encoder = r3d_18()
    encoder.load_state_dict(torch.load(DATA / "r3d_18-b3b3357e.pth", weights_only=True, map_location="cpu"))
    encoder.fc = torch.nn.Identity()
    encoder.cuda().eval()
    local = threading.local()
    handles = []

    def load_clip(row):
        if pixels is not None:
            return pixels[row.index]
        if not hasattr(local, "archive"):
            local.archive = ZipFile(DATA / archive_name)
            handles.append(local.archive)
        positions = ((2*np.arange(16)+1)*int(row.decoded_frames))//32
        wanted = set(positions)
        with av.open(io.BytesIO(local.archive.read(row.entry))) as video:
            stream = video.streams.video[0]
            stream.codec_context.thread_count = 1
            frames = {i: f.reformat(width=171,height=128,format="rgb24").to_ndarray()[8:120,30:142]
                      for i,f in enumerate(video.decode(stream)) if i in wanted}
        return np.stack([frames[i] for i in positions])

    mean = torch.tensor([.43216,.394666,.37645],device="cuda").view(1,3,1,1,1)
    std = torch.tensor([.22803,.22145,.216989],device="cuda").view(1,3,1,1,1)
    outputs = []
    records = list(rows.itertuples())
    try:
        with ThreadPoolExecutor(5) as pool, torch.inference_mode():
            for start in range(0,len(records),8):
                clips = np.stack(list(pool.map(load_clip,records[start:start+8])))
                x = torch.from_numpy(clips).cuda().permute(0,4,1,2,3).float().div_(255)
                x = (x-mean)/std
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    outputs.append(torch.stack([encoder(x),encoder(x.flip([4]))],1).float().cpu().numpy())
                if start % 160 == 0:
                    print("features",start,len(rows),flush=True)
    finally:
        for archive in handles:
            archive.close()
    return np.concatenate(outputs)


def main():
    torch.set_num_threads(2)
    rows = pd.read_csv(OUT/"manifest.csv").query("dataset=='rlvs_full' and fold>=-1").reset_index(drop=True)
    assert rows["clip"].is_unique and len(rows)==1133
    assert set(rows.fold)=={-1,0,1,2,3} and rows.groupby("group").fold.nunique().eq(1).all()
    cache = ROOT/"features.npz"
    if not cache.exists():
        np.savez(cache,clips=rows["clip"].to_numpy(dtype=str),x=features(rows))
    with np.load(cache) as arrays:
        assert np.array_equal(arrays["clips"],rows["clip"])
        x=arrays["x"]
    assert x.shape==(len(rows),2,512) and np.isfinite(x).all()
    predictions=[]
    pairs=[]
    for fold in range(4):
        tr=rows.fold.ge(0)&rows.fold.ne(fold)
        model=LogisticRegression(C=1,max_iter=2000).fit(x[tr].reshape(-1,512),np.repeat(rows.label[tr],2))
        assert model.n_iter_.max()<2000
        np.savez(ROOT/f"head_{fold}.npz",coef=model.coef_,intercept=model.intercept_)
        logits=model.decision_function(x.reshape(-1,512)).reshape(-1,2)
        pred=rows[["clip","group","label","fold"]].rename(columns={"fold":"clip_fold"}).assign(
            fold=fold,raw=logits[:,0],flip=logits[:,1])
        predictions.append(pred)
        for seed in SEEDS:
            ce=pd.read_csv(OLD/"fits"/str(fold)/f"ce_{seed}"/"evaluation.csv.gz").query("rule=='independent' and target=='val'")
            p=pred.query("clip_fold==@fold").merge(ce[["clip","p"]],on="clip",validate="one_to_one")
            assert len(p)==len(ce)==rows.fold.eq(fold).sum()
            good_t=p.raw.gt(0).eq(p.label)
            good_s=p.p.gt(.5).eq(p.label)
            pairs.append(p.assign(seed=seed,corrected=good_t&~good_s,introduced=~good_t&good_s,
                                  both_wrong=~good_t&~good_s,both_right=good_t&good_s))
    pd.concat(predictions).to_csv(ROOT/"teacher_logits.csv.gz",index=False)
    audit=pd.concat(pairs)
    audit.to_csv(ROOT/"development_pairs.csv.gz",index=False)
    counts=audit.groupby(["fold","seed"])[["corrected","introduced","both_wrong","both_right"]].sum()
    counts.to_csv(ROOT/"development_counts.csv")
    print(counts,flush=True)

if __name__=="__main__":
    main()
