"""Apply previously specified source-only learning controls to the untouched SHL preview."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from waveform import features, fit, load, opening, score
from records import records


def main():
    train,_=load()
    batches, meta = [], []
    for r in records():
        x,_,_=opening(r)
        if x is None:
            continue
        x[:,:3] *= r["native_to_si"]
        batches.append(features(x))
        meta.append((r["record"],r["person"]))
    target=np.concatenate(batches)
    ids=pd.DataFrame(meta,columns=["record","person"])
    outputs=[]
    for setting in ["UCI","all_prior"]:
        inputs=[train["UCI"]] if setting=="UCI" else list(train.values())
        for dual in [False,True]:
            q=score(fit(inputs,dual),target,ids,dual)
            q["rank"]=np.arange(1,len(q)+1)
            outputs.append(q.assign(source=setting,sensors="dual" if dual else "acc",auto=q["rank"]<=round(len(q)*13/17)))
    d=pd.concat(outputs,ignore_index=True)
    d.to_csv(HERE/"learned_decisions.csv",index=False)
    a=d[d.auto].copy()
    a["si_wrong"]=a.g.eq(0)&a.wrong
    a["g_wrong"]=a.g.eq(1)&a.wrong
    t=a.groupby(["source","sensors"])[["auto","g","si_wrong","g_wrong"]].sum()
    t.to_csv(HERE/"learned_scores.csv")
    print(t)


if __name__=="__main__":
    main()
