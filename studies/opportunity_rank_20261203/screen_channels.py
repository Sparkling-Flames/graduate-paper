"""Check all officially enabled companion fields, including both adjacent grid parities."""
from zipfile import ZipFile
import argparse
import numpy as np
import pandas as pd
from qualify import ACC, HERE, LABELS, WIDTH


def main(path):
    results = []
    with ZipFile(path) as z:
        for person in range(1,5):
            jacket = [c for start in [38,51,64,77,90] for c in range(start,start+9)]
            cols = jacket if person == 4 else [*range(2,38),*jacket,*range(103,135)]
            context = [c for c in cols if c not in ACC]
            totals = np.zeros((len(context),5),dtype=int)
            for run in range(1,6):
                path_in_zip = f'OpportunityUCIDataset/dataset/S{person}-ADL{run}.dat'
                used = sorted(set(cols+[244]))
                with z.open(path_in_zip) as f:
                    a = pd.read_csv(f,sep=r'\s+',header=None,usecols=[c-1 for c in used])
                rows = np.arange(len(a))
                acc = a[[c-1 for c in ACC]].notna().all(axis=1).to_numpy()
                labels = a[243].to_numpy()
                n = len(a)//WIDTH
                lab = labels[:n*WIDTH].reshape(n,WIDTH)
                ok = (lab == lab[:,:1]).all(1) & np.isin(lab[:,0],LABELS)
                ok &= acc[:n*WIDTH].reshape(n,WIDTH).any(1)
                boundary = WIDTH*(1+np.flatnonzero(ok[1:] & ok[:-1] & (lab[1:,0]==lab[:-1,0])))
                for j,c in enumerate(context):
                    v = a[c-1].to_numpy()
                    source = np.maximum.accumulate(np.where(np.isfinite(v),rows,-1))
                    matched = (source[boundary] >= 0) & (source[boundary] == source[boundary-1])
                    totals[j] += [len(a),np.isnan(v).sum(),len(boundary),matched.sum(),
                                  ((source[1:]==source[:-1]) & (source[1:]>=0) &
                                   (labels[1:]==labels[:-1]) & np.isin(labels[1:],LABELS)).sum()]
            for col,t in zip(context,totals):
                results.append([person,col,*t])
    df=pd.DataFrame(results,columns=['person','column','rows','missing','eligible_boundaries',
                    'shared_boundary','any_phase_same_label_adjacent_rows_sharing_source'])
    df.to_csv(HERE/'official_channel_screen.csv',index=False)
    print(df.groupby('person').agg(fields=('column','size'),with_reuse=('shared_boundary',
          lambda s:(s>0).sum()),max_per_field=('shared_boundary','max')))
    print(df[df.shared_boundary>0].groupby('person').head(8).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive')
    main(parser.parse_args().archive)
