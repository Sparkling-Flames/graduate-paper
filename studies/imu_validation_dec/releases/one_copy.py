"""Post-primary check with one actually published representation per recording."""
import numpy as np
import pandas as pd
from run import HERE, rank_methods


def main():
    base = pd.read_csv(HERE/"decisions.csv.gz").query("method=='individual'")
    rng = np.random.default_rng(917)
    ids = np.sort(base.physical_id.unique())
    assert np.array_equal(ids,np.arange(75))
    out = []
    for trial in range(100):
        assigned = rng.integers(0,2,len(ids)).astype(bool)
        for world, received in enumerate([assigned,~assigned]):
            keep = base.true_g == received[base.physical_id]
            for view,d in base.loc[keep].groupby("view"):
                d = d.set_index("ticket",drop=False)
                d.index.name = "id"
                assert len(d)==75 and d.physical_id.is_unique
                for ranked in rank_methods(d):
                    if ranked.method.iloc[0] not in ("individual","peers","merged_peers"):
                        continue
                    for k in (57,68,71,75):
                        a = ranked.iloc[:k]
                        out.append((trial,world,view,a.method.iloc[0],k,
                                    int((~a.true_g & a.convert).sum()),
                                    int((a.true_g & ~a.convert).sum())))
    df = pd.DataFrame(out,columns="trial world view method budget_per_world si_enlarged missed_g".split())
    df["errors"] = df.si_enlarged+df.missed_g
    paired = df.groupby(["trial","view","method","budget_per_world"])[["si_enlarged","missed_g","errors"]].sum()
    paired.to_csv(HERE/"one_copy_trials.csv.gz")
    summary = paired.groupby(["view","method","budget_per_world"]).errors.agg(["min","median","max"])
    summary.to_csv(HERE/"one_copy_summary.csv")
    print(summary.to_string())


if __name__=="__main__":
    main()
