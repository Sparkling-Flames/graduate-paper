"""Replay feature means from raw runs with pandas and count equal-valued field boundaries."""
import argparse
from zipfile import ZipFile
import numpy as np
import pandas as pd
from qualify import ACC, HERE, WIDTH, columns_for


def main(path):
    index=pd.read_csv(HERE/'window_index.csv')
    cache=np.load(HERE/'window_features.npz')
    results=[]
    with ZipFile(path) as archive:
        for (person,run),g in index.groupby(['person','run']):
            cols=columns_for(person)
            with archive.open(f'OpportunityUCIDataset/dataset/S{person}-ADL{run}.dat') as f:
                raw=pd.read_csv(f,header=None,sep=r'\s+',usecols=[c-1 for c in ACC+cols+[244]])
            fields=raw[[c-1 for c in cols]]
            filled=fields.ffill().to_numpy()
            ids=pd.DataFrame(np.broadcast_to(np.arange(len(raw))[:,None],fields.shape))
            ids=ids.where(fields.notna().to_numpy()).ffill().to_numpy()
            samples=g.first_row.to_numpy()[:,None]+np.arange(WIDTH)
            np.testing.assert_array_equal(raw[243].to_numpy()[samples],
                                          np.broadcast_to(g.label.to_numpy()[:,None],samples.shape))
            expected=filled[samples].mean(1)
            np.testing.assert_allclose(cache['features'][g.index,6:6+len(cols)],expected)
            np.testing.assert_array_equal(cache['source_limits'][g.index,0,:len(cols)],ids[samples[:,0]])
            np.testing.assert_array_equal(cache['source_limits'][g.index,1,:len(cols)],ids[samples[:,-1]])
            ends=samples[::2,-1]
            starts=samples[1::2,0]
            np.testing.assert_array_equal(ends+1,starts)
            same_source=ids[ends]==ids[starts]
            same_value=filled[ends]==filled[starts]
            assert not (same_source & ~same_value).any()
            for j,col in enumerate(cols):
                results.append((person,run,col,len(ends),int(same_source[:,j].sum()),
                    int((~same_source[:,j] & same_value[:,j]).sum())))
    pd.DataFrame(results,columns=['person','run','column','window_pairs','shared_source',
                 'same_boundary_value_distinct_sources']).to_csv(HERE/'field_reuse.csv',index=False)
    print('All companion means, label supports and endpoint donor rows reproduced from raw ADL files.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive')
    main(parser.parse_args().archive)
