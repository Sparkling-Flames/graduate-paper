"""Pair all forced choices by actual recording to audit who gained and lost."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
J=HERE.parents[2]/"studies/journal96/har_pmd"
old=pd.read_csv(J/"results/decisions.csv").query("method=='paired_ratio' and policy=='forced'")
new=pd.read_csv(HERE/"centered_features.csv.gz").query("method=='paired_ratio'")
d=old[["record","encoding","person","low_motion","choice"]].merge(
    new[["record","encoding","choice"]],on=["record","encoding"],suffixes=("_old","_center"),validate="one_to_one")
d=d.merge(pd.read_csv(J/"members.csv")[["record","activity"]],on="record",validate="many_to_one")
for label in ("old","center"):
    d[label]=d["choice_"+label].eq("convert")!=d.encoding.eq("g")
d["event"]=np.select([d.old&~d.center,~d.old&d.center,d.old&d.center],["corrected","damaged","remains_wrong"],default="correct_both")
assert len(d)==2616 and d.record.nunique()==1308 and d.person.nunique()==111
d[d.event!="correct_both"].to_csv(HERE/"forced_changes.csv",index=False)
u=d.groupby("person")[["old","center"]].sum()
u["saved"]=u.old-u.center
u.to_csv(HERE/"forced_by_person.csv")
