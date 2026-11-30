"""Retain only ORIGINAL encodings and contrast waveform review with published-source lookup."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
J = HERE.parent/"journal96"
CORPORA = {"HAR-PMD": ("har_pmd/results", "SI"), "RIDI": ("ridi_results","SI"), "OxIOD": ("oxiod_results","g")}


def score(frame, scenario, trial):
    rows=[]
    tickets=frame[["key"]].drop_duplicates().sort_values("key").copy()
    tickets["ticket"]=np.random.default_rng(917).permutation(len(tickets))
    for method,q in frame.merge(tickets,on="key",validate="many_to_one").groupby("method"):
        a=q.sort_values(["agree_subgroups","distance","ticket"],ascending=[False,True,True]).head(round(len(q)*13/17))
        for domain in ["all",*CORPORA]:
            z=a if domain=="all" else a[a.domain==domain]
            rows.append(dict(scenario=scenario,trial=trial,method=method,domain=domain,
                             submitted=len(q) if domain=="all" else q.domain.eq(domain).sum(),auto=len(z),
                             si_wrong=(z.wrong & z.encoding.eq("SI")).sum(),
                             g_wrong=(z.wrong & z.encoding.eq("g")).sum()))
    return rows


def main():
    src=[]
    for name,(sub,unit) in CORPORA.items():
        d=pd.read_csv(J/sub/"decisions.csv").query("policy == 'forced' and native").copy()
        assert set(d.encoding)=={unit}
        d["domain"]=name
        d["key"]=name+"/"+d.record
        src.append(d)
    frame=pd.concat(src,ignore_index=True)
    assert not frame.duplicated(["key","method"]).any()
    result=score(frame,"all_native",0)
    keys=frame[["key","domain"]].drop_duplicates()
    n=keys.domain.value_counts().min()
    for i in range(100):
        chosen=keys.groupby("domain").sample(n=n,random_state=917+i).key
        result+=score(frame[frame.key.isin(chosen)],"equal_source_size",i)
    r=pd.DataFrame(result)
    r.to_csv(HERE/"native_scores.csv",index=False)
    s=r.groupby(["scenario","domain","method"])[["submitted","auto","si_wrong","g_wrong"]].median()
    s.to_csv(HERE/"native_summary.csv")
    print(s.xs("all",level="domain").to_string())


if __name__=="__main__":
    main()
