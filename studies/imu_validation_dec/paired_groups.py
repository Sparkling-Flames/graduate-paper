"""Verify transfer of the HAR-PMD result outside the 36 people in the original comparison."""
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent


def run(expansion):
    prior=pd.read_csv(expansion/"raw_mechanism/cohort.csv").query("status=='eligible'")
    assert prior.record.is_unique and len(prior)==216 and prior.person.nunique()==36
    first=pd.read_csv(STUDIES/"journal96/har_pmd/results/decisions.csv").query("method=='paired_ratio' and policy=='forced'")
    second=pd.read_csv(HERE/"factorial/centered_features.csv.gz").query("method=='paired_ratio'")
    d=first.merge(second,on=["record","encoding"],suffixes=("_original","_centered"),validate="one_to_one")
    m=pd.read_csv(STUDIES/"journal96/har_pmd/members.csv")
    d=d.merge(m[["record","activity"]],on="record",validate="many_to_one")
    assert len(d)==2616 and d.person.nunique()==111
    d["centered_error"]=d.choice_centered.eq("convert")!=d.encoding.eq("g")
    d["fixed"]=d.wrong & ~d.centered_error
    d["damaged"]=~d.wrong & d.centered_error
    d["people_group"]="other_people"
    d.loc[d.person.isin(prior.person),"people_group"]="other_records_of_prior_people"
    d.loc[d.record.isin(prior.record),"people_group"]="original_216"
    rows=[]
    for level in ("people_group","activity"):
        for group,g in d.groupby(level):
            by_person=g.groupby("person")[["wrong","centered_error"]].sum()
            delta=by_person.wrong-by_person.centered_error
            rows.append(dict(level=level,group=group,people=len(delta),records=g.record.nunique(),original=g.wrong.sum(),
                             centered=g.centered_error.sum(),fixed=g.fixed.sum(),damaged=g.damaged.sum(),
                             people_better=(delta>0).sum(),people_tied=(delta==0).sum(),people_worse=(delta<0).sum()))
    out=pd.DataFrame(rows)
    assert (out.original-out.centered==out.fixed-out.damaged).all()
    out.to_csv(HERE/"har_paired_groups.csv",index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else STUDIES/"journal_expansion_20261201")
