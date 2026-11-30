"""Match source windows by unit-invariant motion shape, with and without angular amplitude."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from waveform import G, load

HERE = Path(__file__).resolve().parent


def run():
    data, ids = load()
    src = data.pop("UCI")
    rows = []
    # Each arm has 64 neighbors, identical residual aggregation, and no target calibration.
    for name, cols in [("acc_shape", [1,2,3,4,5,6]), ("gyro_level", [7]),
                       ("acc_shape_gyro_level", [1,2,3,4,5,6,7])]:
        span = np.subtract(*np.quantile(src[:,cols],[.75,.25],axis=0))
        span[span < 1.e-8] = 1.
        nn = NearestNeighbors(n_neighbors=64).fit(src[:,cols]/span)
        for corpus,v in data.items():
            neighbors = nn.kneighbors(v[:,cols]/span, return_distance=False)
            expected = np.median(src[neighbors,0],axis=1)
            if name == "acc_shape":
                expected[v[:,0] <= np.log(1e-12)] = np.median(src[:,0])
            residual = (v[:,0]-expected).reshape(-1,32)
            outputs=[]
            for g in [0,1]:
                r=residual-g*np.log(G)
                d=np.median(r,axis=1)
                predict=d < -np.log(G)/2
                sub=np.median(r.reshape(-1,4,8),axis=2)<-np.log(G)/2
                distance=np.abs(d+predict*np.log(G))
                outputs.append(ids[corpus].assign(g=g,wrong=predict!=g,agree=(sub==predict[:,None]).sum(1),distance=distance))
            q=pd.concat(outputs).sort_values(["record","g"]).reset_index(drop=True)
            q["ticket"]=np.random.default_rng(917).permutation(len(q))
            q=q.sort_values(["agree","distance","ticket"],ascending=[False,True,True])
            q["rank"]=np.arange(1,len(q)+1)
            rows.append(q.assign(method=name,corpus=corpus,auto=q["rank"]<=round(13/17*len(q))))
    all_rows=pd.concat(rows,ignore_index=True)
    all_rows.to_csv(HERE/"neighbor_decisions.csv.gz",index=False)
    sel=all_rows[all_rows.auto].copy()
    sel["si_wrong"]=sel.g.eq(0)&sel.wrong
    sel["g_wrong"]=sel.g.eq(1)&sel.wrong
    summary=sel.groupby(["corpus","method"])[["auto","g","si_wrong","g_wrong"]].sum()
    print(summary.to_string())
    summary.to_csv(HERE/"neighbor_scores.csv")


if __name__=="__main__":
    run()
