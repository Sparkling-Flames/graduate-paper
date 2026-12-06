"""Fit the expanded-source cohort and evaluate both cohorts on identical clips."""
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from prepare_round import DATA, OUT, RESULTS
from evaluate import block_draws, macro_from_counts, prediction_rows
from train import SEEDS, TEACHER_SEED, Model, predict, train


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    train("rlvs_full", work=OUT)
    manifest = pd.read_csv(OUT / "manifest.csv")
    scores, predictions, contrasts = [], [], []
    designs = [("teacher", TEACHER_SEED)] + [(m, s) for s in SEEDS for m in ("ce","ls","kd")]
    for target, split in [("rlvs_full","new_test"), ("owf","external_test"), ("hockey","test")]:
        part = manifest[(manifest.dataset == target) & (manifest.split == split)].reset_index(drop=True)
        assert part["clip"].is_unique and part.visual_group.is_unique
        raw = np.load(DATA / f"{target}_rgb.npy", mmap_mode="r")
        frames = torch.from_numpy(raw[part["index"].to_numpy()]).cuda()
        labels = part.label.to_numpy()
        blocks, draws = block_draws(part)
        for cohort, folder in [("pilot", RESULTS / "rlvs"), ("expanded", OUT / "rlvs_full")]:
            values, boot = {}, {}
            for method, seed in designs:
                run = folder / f"{method}_{seed}"
                done = json.loads((run/"done.json").read_text())
                model = Model(done["width"]).to(device="cuda", memory_format=torch.channels_last_3d)
                model.load_state_dict(torch.load(run/"best.pt",weights_only=True,map_location="cpu"))
                g = prediction_rows(part, cohort, method, seed, "best", done["selected_epoch"],predict(model,frames))
                predictions.append(g)
                counts = np.bincount(4*blocks+2*labels+g.prediction.to_numpy(),
                                     minlength=4*draws.shape[1]).reshape(-1,4)
                values[method,seed] = f1_score(labels,g.prediction,average="macro")*100
                np.testing.assert_allclose(values[method,seed],100*macro_from_counts(counts.sum(0)))
                boot[method,seed] = 100*macro_from_counts(draws @ counts)
                tn,fp,fn,tp = counts.sum(0)
                scores.append(dict(cohort=cohort,target=target,method=method,seed=seed,
                                   epoch=done["selected_epoch"],weight=(run/"best.pt").relative_to(OUT.parent).as_posix(),
                                   clips=len(labels),macro_f1_pct=values[method,seed],tn=tn,fp=fp,fn=fn,tp=tp))
            for method,base in [("kd","ls"),("kd","ce"),("teacher","ls")]:
                keys = [(method,TEACHER_SEED if method=="teacher" else s) for s in SEEDS]
                deltas = [values[k]-values[base,s] for k,s in zip(keys,SEEDS)]
                sampled = np.mean([boot[k]-boot[base,s] for k,s in zip(keys,SEEDS)],axis=0)
                lo,hi = np.quantile(sampled,[.025,.975])
                contrasts.append(dict(cohort=cohort,target=target,comparison=f"{method}-{base}",
                                      **{f"delta_{s}":d for s,d in zip(SEEDS,deltas)},
                                      mean_pp=np.mean(deltas),low95=lo,high95=hi))
    for name,df in [("predictions",pd.concat(predictions)),("scores",pd.DataFrame(scores)),
                    ("contrasts",pd.DataFrame(contrasts))]:
        df.to_csv(OUT/f"{name}.csv",index=False)
    print(pd.DataFrame(scores).groupby(["cohort","target","method"]).macro_f1_pct.mean())
    print(pd.DataFrame(contrasts).to_string(index=False))


if __name__ == "__main__":
    main()
