"""Count target overlap with any actual training anchor in the same fitted arm."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    a=pd.read_csv(HERE/'assignment.csv.gz')
    limits=np.load(HERE/'window_features.npz')['source_limits']
    counts=[]
    for (fold,run,p),g in a.groupby(['outer','current','person']):
        # For a fixed field its source row is nondecreasing. For two disjoint
        # windows an intersection implies equality at the facing endpoints.
        tr=limits[g.same_anchor]
        te=limits[g.target]
        shared=np.zeros(len(te),dtype=bool)
        for j in range(12 if p==4 else 15):
            shared |= np.isin(te[:,0,j],tr[:,1,j]) | np.isin(te[:,1,j],tr[:,0,j])
        assert not ((g.shared_fields.to_numpy()>0)&~shared).any()
        counts.append((fold,run,p,len(g),int((g.shared_fields>0).sum()),int(shared.sum())))
    frame=pd.DataFrame(counts,columns=['fold','run','person','target_uses','paired_overlap','any_anchor_overlap'])
    frame.to_csv(HERE/'training_exposure.csv',index=False)
    print(frame.groupby('person')[['target_uses','paired_overlap','any_anchor_overlap']].sum())


if __name__=='__main__':
    main()
