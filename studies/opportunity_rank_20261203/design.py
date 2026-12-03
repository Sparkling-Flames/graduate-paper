"""Create identical validation targets and class-matched training arms before fitting."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def spaced(rows, n):
    return rows[((np.arange(n) + .5) * len(rows) / n).astype(int)]


def main():
    index = pd.read_csv(HERE/'window_index.csv')
    cache = np.load(HERE/'window_features.npz')
    source, context = cache['source_limits'], cache['features'][:, 6:]
    anchor = index[index.window % 2 == 0]
    plans = []
    for outer in range(1, 6):
        inner = [(outer - 1 + delta) % 5 + 1 for delta in range(1, 5)]
        for j, current in enumerate(inner):
            other = inner[(j + 1) % 4]
            for (person, label), group in anchor.groupby(['person', 'label']):
                left = group.index[group.run == current].to_numpy()
                right = group.index[group.run == other].to_numpy()
                n = min(len(left), len(right))
                a, b = spaced(left, n), spaced(right, n)
                t = a + 1
                assert (index.loc[t,'window'].to_numpy() == index.loc[a,'window'].to_numpy()+1).all()
                assert (index.loc[t,['person','run','label']].to_numpy() ==
                        index.loc[a,['person','run','label']].to_numpy()).all()
                share = ((source[a,1] >= 0) & (source[a,1] == source[t,0])).sum(1)
                changed = (context[a] != context[b]).any(1)
                plans.append(pd.DataFrame(dict(outer=outer,current=current,other=other,
                    person=person,label=label,target=t,same_anchor=a,other_anchor=b,
                    shared_fields=share,swap_changes_vector=changed)))
    plan = pd.concat(plans,ignore_index=True)
    plan.to_csv(HERE/'assignment.csv.gz',index=False)
    print(plan.groupby('outer').agg(target_uses=('target','size'),
          shared=('shared_fields',lambda s:(s>0).sum()),changed=('swap_changes_vector','sum')))


if __name__ == '__main__':
    main()
