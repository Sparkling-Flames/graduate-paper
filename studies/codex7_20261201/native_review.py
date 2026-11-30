"""Blind review of untouched native files when the incoming queue is provisionally taken as SI."""
import numpy as np
import pandas as pd
from native_queue import HERE, J, CORPORA


def main():
    groups=[]
    for corpus,(sub,_) in CORPORA.items():
        q=pd.read_csv(J/sub/"decisions.csv").query("policy=='forced' and native").copy()
        groups.append(pd.DataFrame(dict(record=corpus+"/"+q.record,method=q.method,corpus=corpus,
                    g=q.encoding.eq("g"),flag=q.choice.eq("convert"),agree=q.agree_subgroups,confidence=-q.distance)))
    learned=pd.read_csv(HERE/"waveform_predictions.csv.gz").query("source=='UCI'")
    for corpus,(_,unit) in CORPORA.items():
        z=learned[(learned.target==corpus)&(learned.g==int(unit=="g"))]
        groups.append(pd.DataFrame(dict(record=corpus+"/"+z.record,method="tree_"+z.sensors,corpus=corpus,
                    g=z.g.astype(bool),flag=z.p_g>.5,agree=z.agreement,confidence=z.margin)))
    full=pd.concat(groups,ignore_index=True)
    keys=full[["record"]].drop_duplicates().sort_values("record").copy()
    keys["ticket"]=np.random.default_rng(917).permutation(len(keys))
    rows=[]
    for method,subset in full.merge(keys,on="record",validate="many_to_one").groupby("method"):
        # Among default-SI predictions, audit uncertain ones before confident ones.
        mult=np.where(subset.flag,1,-1)
        ranked=subset.assign(support=mult*subset.agree, strength=mult*subset.confidence).sort_values(
            ["flag","support","strength","ticket"],ascending=[False,False,False,True])
        for budget in [10,25,50,85,100,145,len(ranked)]:
            found=ranked.head(budget).g.sum()
            rows.append(dict(method=method,budget=budget,n=len(ranked),available_g=ranked.g.sum(),found_g=found,
                             si_checked=budget-found,expected_random=budget*ranked.g.mean()))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/"native_review.csv",index=False)
    print(out.pivot(index="method",columns="budget",values="found_g"))


if __name__=="__main__":
    main()
