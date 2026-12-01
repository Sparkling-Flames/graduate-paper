"""Frozen bidirectional, leave-one-person-out UTD-MHAD replication."""
import argparse
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import loadmat
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
PAIRS = {1: "swipe", 9: "circle", 24: "sit_stand"}
SIGN = np.array([1, 1, 1, -1, -1, -1])


def extract(path):
    inventory, phases = [], []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            match = re.search(r"a(\d+)_s(\d+)_t(\d+)_inertial\.mat$", name)
            if not match:
                continue
            action, person, trial = map(int, match.groups())
            if action not in set(PAIRS) | {n + 1 for n in PAIRS}:
                continue
            x = loadmat(archive.open(name))["d_iner"]
            ok = x.ndim == 2 and x.shape[1] == 6 and len(x) >= 8 and np.isfinite(x).all()
            inventory.append((action, person, trial, len(x), x.shape[1], bool(ok)))
            if ok:
                t = np.arange(len(x))
                grid = np.linspace(t[0], t[-1], 64)
                phase = np.column_stack([np.interp(grid, t, col) for col in x.T])
                phases.append((action, person, trial, phase.reshape(16, 4, 6).mean(1)))
    pd.DataFrame(inventory, columns=["action","person","trial","samples","channels","eligible"]).to_csv(HERE/"inventory.csv",index=False)
    return tuple(np.array(items) for items in zip(*phases))


def mixed_training_order(candidates, people, seed):
    rng = np.random.default_rng(seed)
    by_person = [list(rng.permutation(candidates[people[candidates] == person]))
                 for person in rng.permutation(np.unique(people[candidates]))]
    return [group[round_id] for round_id in range(max(map(len, by_person)))
            for group in by_person if round_id < len(group)]


def evaluate_fold(first, held, actions, people, trials, x):
    select = (actions == first) | (actions == first + 1)
    test = np.flatnonzero(select & (people == held))
    train = np.flatnonzero(select & (people != held))
    labels = actions - first
    out = []

    def evaluate(source, mode, seed, bank, y, real_labels, opposite_real, synthetic):
        for features in ["full","endpoint"]:
            def transform(a):
                if features == "endpoint":
                    return a[:, -4:].mean(1) - a[:, :4].mean(1)
                return a.reshape(len(a), -1)
            model = ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17,n_jobs=1)
            pred = model.fit(transform(bank), y).predict(transform(x[test]))
            for target in [0,1]:
                mask = labels[test] == target
                out.append((PAIRS[first],first,held,source,mode,seed,features,real_labels,opposite_real,
                            synthetic,first+target,int(mask.sum()),int((pred[mask]==target).sum())))

    evaluate("both","full_real",0,x[train],labels[train],len(train),-1,0)
    for ref in [0,1]:
        source = first + ref
        base = train[labels[train] == ref]
        target_lookup = {(people[i],trials[i]): i for i in train[labels[train] != ref]}
        matched = np.array([i for i in base if (people[i],trials[i]) in target_lookup],int)
        y = np.repeat([ref,1-ref],len(base))
        by_mode = {"plain": x[base,::-1], "physical": x[base,::-1]*SIGN, "sign_only": x[base]*SIGN}
        for mode, synthetic in by_mode.items():
            evaluate(source,mode,0,np.concatenate([x[base],synthetic]),y,len(base),0,len(base))
        for seed in [17,29,43]:
            order = mixed_training_order(matched,people,seed)
            for mode,budget in [("one_real",1),("two_real",2),("half_real",len(base)//2)]:
                assert len(order) >= budget
                replace = set(order[:budget])
                keep = np.array([target_lookup[(people[i],trials[i])] if i in replace else i for i in base])
                assert len(keep)==len(base) and np.sum(labels[keep] != ref) == budget
                evaluate(source,mode,seed,x[keep],labels[keep],len(keep),budget,0)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--jobs",default=4,type=int)
    args = parser.parse_args()
    actions, people, trials, phases = extract(args.archive)
    assert len(set(zip(actions,people,trials))) == len(actions)
    assert set(people) == set(range(1,9))
    folds = Parallel(n_jobs=args.jobs)(
        delayed(evaluate_fold)(first,held,actions,people,trials,phases) for first in PAIRS for held in sorted(set(people)))
    df = pd.DataFrame([r for result in folds for r in result], columns=[
        "pair","first","held","source","method","seed","features","n_real_train","n_opposite_real_train",
        "n_synthetic","target","test","correct"])
    df.to_csv(HERE/"folds.csv",index=False)
    report = df.groupby(["pair","first","source","method","seed","features","target"],as_index=False)[["test","correct"]].sum()
    report["recall"] = report.correct/report.test
    report["balanced_accuracy"] = report.groupby(["pair","source","method","seed","features"]).recall.transform("mean")
    assert (report.test > 0).all()
    assert (df.groupby(["pair","source","method","seed","features"]).held.nunique()==8).all()
    report.to_csv(HERE/"summary.csv",index=False)
    print(df.groupby(["pair","features"]).size().to_string())


if __name__ == "__main__":
    main()
