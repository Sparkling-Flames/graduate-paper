"""Recheck chronological windows, decisions and pair counts without refitting."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.stats import wasserstein_distance

from gaps import HERE, DATA, summary, ranked


def independent(record, inv, decisions):
    with np.load(DATA/(record+".npz")) as f:
        v=f["values"]
        assert bool(f["whole"])
    t=v[:,0]
    cuts=np.flatnonzero((np.diff(t)<=0)|(np.diff(t)>.150000001))+1
    assert np.isfinite(v[:,:7]).all()
    energy=[]
    confirmed=[]
    max_time=-np.inf
    for block in np.split(v,cuts):
        block=block[block[:,0]>max_time]
        if len(block)==0:
            continue
        max_time=block[-1,0]
        start=block[0,0]
        while start+3<=max_time+1e-10:
            grid=start+np.arange(300)*.01
            xs=np.array([np.interp(grid,block[:,0],x) for x in block[:,1:7].T])
            down=resample_poly(xs,1,5,axis=1,padtype="line")
            energy.append(np.log(np.maximum([np.sqrt(np.mean(y*y)) for y in np.split(down,2)],1e-12)))
            confirmed.append(block[np.flatnonzero(block[:,0]>=start+3-1e-10)[0],0]-t[0])
            start+=3
        if len(energy)>=32:
            break
    with np.load(HERE.parent/"02/window_energy.npz") as z:
        a,g=z["UCI"].T
    checked=0
    for n,mode in [(1,"first3"),(8,"accumulate8"),(32,"accumulate32")]:
        row=inv[(inv.record==record)&(inv.strategy==mode)].iloc[0]
        assert row.available==(len(energy)>=n)
        if not row.available:
            continue
        assert np.isclose(confirmed[n-1],row.elapsed)
        x,y=np.asarray(energy[:n]).T
        for m,z,ref in [("acc_w1",x,a),("paired_w1",x-y,a-g)]:
            for enc,delta in [("SI",0.),("g",-np.log(9.80665))]:
                loss=[wasserstein_distance(z+delta+shift,ref) for shift in (0.,np.log(9.80665))]
                rr=decisions[(decisions.record==record)&(decisions.strategy==mode)&
                             (decisions.method==m)&(decisions.encoding==enc)].iloc[0]
                assert (loss[1]<loss[0])==rr.convert
                assert np.isclose(min(loss),rr.distance)
                checked+=1
    return checked


def main():
    inv=pd.read_csv(HERE/"recordings.csv")
    d=pd.read_csv(HERE/"decisions.csv.gz")
    checked={r:independent(r,inv,d) for r in ["2_crutches_phone_indoor","93_crutches_phone_indoor"]}
    assert np.array_equal(d.wrong,d.convert!=d.encoding.eq("g"))
    stats=pd.read_csv(HERE/"comparison.csv")
    for r in stats[stats.scope.eq("available")].itertuples():
        b=d[d.strategy.eq(r.strategy)&d.method.eq(r.method)]
        auto=b if r.policy=="forced" else b[b[r.policy]]
        assert len(auto)==r.automatic
        assert (auto.encoding.eq("SI")&auto.convert).sum()==r.SI_wrong
        assert (auto.encoding.eq("g")&~auto.convert).sum()==r.g_wrong
    source=d.drop(columns=["rank","queue","ticket"])
    by_limit=[]
    profiles=[]
    for mode,cohort in inv.groupby("strategy"):
        ids=cohort.loc[cohort.elapsed.le(96),"record"]
        if len(ids):
            sub=source[source.record.isin(ids)&source.strategy.eq(mode)]
            by_limit.append(summary(sub,"seen_by_96"))
            if mode=="accumulate8":
                both=source[source.record.isin(ids)&source.strategy.isin(["first3",mode])]
                by_limit.append(summary(both,"accumulate8_seen_by_96_support"))
    pd.concat(by_limit).to_csv(HERE/"deadline.csv",index=False)
    for (mode,m),q in d[d.queue].groupby(["strategy","method"]):
        for person,h in q.groupby("person"):
            profiles.append(dict(strategy=mode,method=m,person=person,automatic=len(h),
                       SI_wrong=(h.wrong & h.encoding.eq("SI")).sum(),
                       g_wrong=(h.wrong & h.encoding.eq("g")).sum()))
    pd.DataFrame(profiles).to_csv(HERE/"person_errors.csv",index=False)
    print("Independent SciPy (real decisions checked):",checked,". Confirmed all available-support summary counts.")


if __name__=="__main__":
    main()
