"""Count source-family, subject and subject-activity overlap for the two RealWorld placements."""
from pathlib import Path
from zipfile import ZipFile
from itertools import permutations
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[3]/"data"
domains=["RealWorld_thigh","RealWorld_waist"]
archive_names={"v1":"DAGHAR_standardized_v1.zip","v2":"DAGHAR_standardized_v2.zip","native":"DAGHAR_baseline.zip"}

def view(z,domain,split):
    suffix=f"{domain}/{split}.csv"
    names=[name for name in z.namelist() if name==suffix or name.endswith("/"+suffix)]
    assert len(names)==1,names
    with z.open(names[0]) as f:
        d=pd.read_csv(f,usecols=["user","activity code","standard activity code","window"])
    assert d["user"].str.fullmatch(r"proband\d+").all()
    assert d["activity code"].notna().all()
    return d

allrows=[]
manifest=[]
for version,path in archive_names.items():
    with ZipFile(DATA/path) as z:
        tables={(domain,s):view(z,domain,s) for domain in domains for s in ["train","validation","test"]}
    for (domain,split),df in tables.items():
        for (uid,act,std),n in df.groupby(["user","activity code","standard activity code"]).size().items():
            manifest.append((version,domain,split,uid,act,std,n))
    for source,target in permutations(domains):
        for s,t in [("train","test"),("train+validation","test"),("test","test"),("train","train"),("validation","validation")]:
            a=pd.concat([tables[source,k] for k in s.split("+")])
            b=tables[target,t]
            sa=set(a.user)
            sb=set(b.user)
            pairs=set(zip(a.user,a["activity code"]))
            pb=set(zip(b.user,b["activity code"]))
            shared=sa&sb
            same=b.user.isin(shared)
            acts=[key in pairs for key in zip(b.user,b["activity code"])]
            allrows.append((version,source,s,target,t,len(a),len(b),len(sa),len(sb),len(shared),len(pairs),len(pb),
                            len(pairs&pb),int(same.sum()),sum(acts),",".join(sorted(shared))))
    for domain in domains:
        assert not set(tables[domain,"test"].user)&set(tables[domain,"train"].user)
m=pd.DataFrame(manifest,columns=["version","domain","split","person","activity","standard_activity","windows"])
m.to_csv(HERE/"person_activity.csv",index=False)
out=pd.DataFrame(allrows,columns=["version","source","source_split","target","target_split","source_windows","target_windows",
           "source_people","target_people","shared_people","source_subject_activity","target_subject_activity","shared_subject_activity",
           "target_seen_person_windows","target_seen_person_activity_windows","shared_people_ids"])
out.to_csv(HERE/"overlap.csv",index=False)
print(out[(out.source_split=="train")&(out.target_split=="test")].iloc[:,:-1].to_string(index=False))
print(out[(out.source_split=="test")&(out.target_split=="test")][["version","source","source_people","target_people","shared_people","shared_subject_activity","shared_people_ids"]].to_string(index=False))
