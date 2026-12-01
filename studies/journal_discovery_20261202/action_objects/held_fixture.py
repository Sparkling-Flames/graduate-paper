"""Post-hoc check: predict direction without telling the arm-only classifier the fixture."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from reversal import extract, HERE

def run(archive):
    users, records, objects, labels, waves = map(np.array, zip(*extract(archive)))
    arms = waves[:, :, :12]
    signs = np.array([1,1,1,-1,-1,-1]*2)
    rows = []
    for person in np.unique(users):
        for unseen in [False, True]:
            for excluded in (np.unique(objects) if unseen else [None]):
                train = users != person
                test = users == person
                if unseen:
                    train &= objects != excluded
                    test &= objects == excluded
                for method in ["real", "real_half", "open_physical","open_plain","open_sign"]:
                    if method == "real_half":
                        ids=np.flatnonzero(train).reshape(-1,2)
                        assert np.all(labels[ids] == [0,1])
                        keep=ids[np.arange(len(ids)),np.arange(len(ids)) % 2]
                        x,y=arms[keep],labels[keep]
                    elif method == "real":
                        x,y=arms[train],labels[train]
                    else:
                        a=arms[train & (labels==0)]
                        rev=a*signs if method=="open_sign" else a[:,::-1] * (signs if method=="open_physical" else 1)
                        x,y=np.concatenate([a,rev]),np.repeat([0,1],len(a))
                    clf=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17)
                    clf.fit(x.reshape(len(x),-1),y)
                    if not test.any():
                        continue
                    pred=clf.predict(arms[test].reshape(test.sum(),-1))
                    for obj in np.unique(objects[test]):
                        for label in [0,1]:
                            match=(objects[test]==obj)&(labels[test]==label)
                            rows.append((person,obj,unseen,method,label,match.sum(),(pred[match]==label).sum()))
    out=pd.DataFrame(rows,columns=["person","fixture","fixture_held_out","method","close","n","correct"])
    out.to_csv(HERE/"held_fixture.csv",index=False)
    print(out.groupby(["fixture_held_out","method"])[["correct","n"]].sum())

if __name__=="__main__":
    run(Path(sys.argv[1]))
