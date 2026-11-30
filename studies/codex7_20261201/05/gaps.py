"""Score only the complete HAR-PMD files excluded by the frozen 96-second rule."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
J = HERE.parents[1] / "journal96"
sys.path[:0] = [str(HERE.parent / "02"), str(J)]
from diagnose import METHODS, candidates
from evaluate import fit_reference, stretches

DATA = J.parents[1] / "data/HAR_PMD_openings"
STRATEGIES = ("first3", "continuous24", "accumulate8", "accumulate32")


def windows(values):
    t, v = values[:, 0], values[:, 1:7]
    out = []
    latest = -np.inf
    for k, rows in enumerate(stretches(t, v)):
        rows = rows[t[rows] > latest]
        if not len(rows):
            continue
        ts = t[rows]
        latest = ts[-1]
        count = int((ts[-1] - ts[0] + 1e-10) // 3)
        for j in range(count):
            start = ts[0] + 3*j
            stop = start + 3
            left = max(0, np.searchsorted(ts,start,side="right")-1)
            right = np.searchsorted(ts,stop-1e-10)
            raw = rows[left:right+1]
            grid = start + np.arange(300)/100
            x = np.stack([np.interp(grid,t[raw],axis[raw]) for axis in v.T])
            x = resample_poly(x,1,5,axis=1,padtype="line")[None,:,:]
            logs = np.array(fit_reference(x)).ravel()
            out.append((k,start,stop,t[raw[-1]],raw[0],raw[-1],*logs))
    return pd.DataFrame(out,columns=["segment","start","stop","seen","left","right","a","g"])


def select(w):
    if len(w):
        yield "first3",w.iloc[:1]
    for _,s in w.groupby("segment",sort=False):
        if len(s)>=8:
            yield "continuous24",s.iloc[:8]
            break
    for n in [8,32]:
        if len(w)>=n:
            yield f"accumulate{n}",w.iloc[:n]


def layout_check():
    record = "2_crutches_phone_indoor"
    with np.load(DATA / (record+".npz")) as z:
        assert bool(z["whole"])
        v = z["values"]
    w = windows(v)
    assert w.segment.nunique() > 1
    for row in w.itertuples():
        t = v[row.left:row.right+1,0]
        assert np.isfinite(v[row.left:row.right+1,:7]).all()
        assert (np.diff(t)>0).all() and (np.diff(t)<=.150000001).all()
        assert t[0] <= row.start+1e-10 and t[-1] >= row.stop-1e-10
    assert np.all(w.start.to_numpy()[1:] >= w.stop.to_numpy()[:-1]-1e-10)
    w.drop(columns=["a","g"]).to_csv(HERE/"time_audit.csv",index=False)
    print(record,len(w),w.segment.nunique())


def ranked(d):
    ticket=d[["record","encoding"]].drop_duplicates().sort_values(["record","encoding"]).copy()
    ticket["ticket"]=np.random.default_rng(917).permutation(len(ticket))
    x=d.merge(ticket,on=["record","encoding"],validate="many_to_one").sort_values(
        ["agree","distance","ticket"],ascending=[False,True,True])
    x["rank"]=x.groupby(["strategy","method"]).cumcount()+1
    x["queue"]=x["rank"]<=np.floor(x.groupby(["strategy","method"])["rank"].transform("size")*13/17+.5)
    return x


def summary(d,scope):
    dd=ranked(d)
    out=[]
    for (mode,m),g in dd.groupby(["strategy","method"]):
        for policy in ["forced","queue","selective"]:
            if mode=="first3" and policy=="selective":
                continue
            s=g if policy=="forced" else g[g[policy]]
            si=s[s.encoding.eq("SI")]
            gg=s[s.encoding.eq("g")]
            out.append(dict(scope=scope,strategy=mode,method=m,policy=policy,
                            files=g.record.nunique(),auto_files=s.record.nunique(),auto_people=s.person.nunique(),
                            automatic=len(s),auto_SI=len(si),SI_wrong=si.wrong.sum(),
                            auto_g=len(gg),g_wrong=gg.wrong.sum()))
    return pd.DataFrame(out)


def score():
    catalog=pd.read_csv(J/"har_pmd/results/recordings.csv")
    eligible=set(catalog.loc[catalog.status.eq("eligible"),"person"])
    excluded=catalog[catalog.status.ne("eligible")]
    assert len(excluded)==132 and excluded.person.nunique()==13
    with np.load(HERE.parent/"02/window_energy.npz") as z:
        a,g=z["UCI"].T
    assert len(a)==2420
    src=np.stack([np.sort(a),np.sort(a-g)])
    ref=np.array([np.median(a-g),np.median(a)-np.median(g),np.quantile(a,.75)])
    meta=[]
    results=[]
    for entry in excluded.itertuples():
        with np.load(DATA/(entry.record+".npz")) as z:
            assert bool(z["whole"])
            v=z["values"]
        w=windows(v)
        groups=dict(select(w))
        for name in STRATEGIES:
            block=groups.get(name)
            md=dict(record=entry.record,person=entry.person,new_person=entry.person not in eligible,
                    strategy=name,total_windows=len(w))
            if block is None:
                meta.append(dict(**md,available=False))
                continue
            md.update(available=True,elapsed=block.seen.iloc[-1]-v[0,0],segments=block.segment.nunique())
            meta.append(md)
            x=block[["a","g"]].to_numpy()
            whole=candidates(x,src,ref)
            parts=[candidates(s,src,ref) for s in np.split(x,4)] if len(x)>1 else []
            for i,enc in enumerate(["g","SI"]):
                conv=whole[:,i+1]<whole[:,i]
                agree=sum(((y[:,i+1]<y[:,i])==conv).astype(int) for y in parts) if parts else np.zeros(len(METHODS),int)
                for j,m in enumerate(METHODS):
                    loss=whole[j,i+int(conv[j])]
                    results.append(dict(**md,method=m,encoding=enc,convert=conv[j],
                                        wrong=conv[j]!=(enc=="g"),agree=agree[j],distance=loss,
                                        selective=agree[j]==4 and loss<=np.log(2)))
    inv=pd.DataFrame(meta)
    d=pd.DataFrame(results)
    inv.to_csv(HERE/"recordings.csv",index=False)
    ranked(d).to_csv(HERE/"decisions.csv.gz",index=False)
    inc=inv[inv.available]
    by_person=inv.assign(in96=inv.elapsed.le(96)).groupby(["person","new_person","strategy"]).agg(
        excluded=("record","size"),available=("available","sum"),within96=("in96","sum")).reset_index()
    by_person.to_csv(HERE/"people.csv",index=False)
    cov=[]
    for mode,b in inc.groupby("strategy"):
        for limit,sub in [("full",b),("in96",b[b.elapsed<=96])]:
            qs=sub.elapsed.quantile([.25,.50,.75,.90,1.]).to_numpy()
            cov.append(dict(strategy=mode,limit=limit,files=len(sub),people=sub.person.nunique(),
                            new_people=sub.loc[sub.new_person,"person"].nunique(),
                            p25=qs[0],p50=qs[1],p75=qs[2],p90=qs[3],max=qs[4]))
    pd.DataFrame(cov).to_csv(HERE/"coverage.csv",index=False)
    scopes={"available":d}
    for mode in ["continuous24","accumulate32"]:
        ids=inc.loc[inc.strategy.eq(mode),"record"]
        scopes[mode+"_support"]=d[d.record.isin(ids)]
    out=pd.concat([summary(s,scope) for scope,s in scopes.items()],ignore_index=True)
    out.to_csv(HERE/"comparison.csv",index=False)
    intersections=[]
    for scope,s in scopes.items():
        q=ranked(s)
        for mode,b in q.groupby("strategy"):
            for policy in ["forced","queue","selective"]:
                if mode=="first3" and policy=="selective":
                    continue
                auto=b if policy=="forced" else b[b[policy]]
                for single,dual in [("acc_q75","paired_ratio"),("acc_w1","paired_w1")]:
                    x=auto[auto.method.eq(single)].merge(auto[auto.method.eq(dual)],on=["record","encoding"],suffixes=("_single","_dual"))
                    for enc,y in x.groupby("encoding"):
                        intersections.append(dict(scope=scope,strategy=mode,policy=policy,single=single,dual=dual,
                            encoding=enc,common=len(y),single_wrong=y.wrong_single.sum(),dual_wrong=y.wrong_dual.sum()))
    pd.DataFrame(intersections).to_csv(HERE/"common_automatic.csv",index=False)
    print(pd.DataFrame(cov).to_string(index=False))


if __name__=="__main__":
    if sys.argv[1:]==["audit"]:
        layout_check()
    else:
        score()
