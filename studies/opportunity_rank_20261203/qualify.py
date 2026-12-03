"""Trace recorded supports of official mode R, then isolate nonoverlapping ADL windows."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LABELS = (1, 2, 4, 5)
WIDTH = 15
ACC = [38, 39, 40]
CONTEXT = [*range(54, 60), *range(80, 86)]


def columns_for(person):
    return CONTEXT if person == 4 else CONTEXT + [2, 3, 4]


def read_run(archive, person, name):
    columns = [c-1 for c in [1, *ACC, *columns_for(person), 244]]
    path = f"OpportunityUCIDataset/dataset/S{person}-{name}.dat"
    with archive.open(path) as stream:
        return pd.read_csv(stream, sep=r"\s+", header=None,
                           usecols=columns)[columns].to_numpy()


def examine(a, person, run, windows, features, sources, coverage):
    raw = a[:, 4:-1]
    row = np.arange(len(a))[:, None]
    source = np.maximum.accumulate(np.where(np.isfinite(raw), row, -1), axis=0)
    filled = raw[source.clip(0), np.arange(raw.shape[1])]
    stop = len(a) // WIDTH * WIDTH
    def blocks(values):
        return values[:stop].reshape(-1, WIDTH, *values.shape[1:])
    acc = blocks(a[:, 1:4]).copy()
    context = blocks(filled)
    ids = blocks(source)
    labels = blocks(a[:, -1])
    times = blocks(a[:, 0])
    pure = (labels == labels[:, :1]).all(1)
    observed = np.isfinite(acc).all(2)
    complete = observed.all(1)
    valid = pure & np.isin(labels[:, 0], LABELS) & observed.any(1)
    for idx in np.flatnonzero(valid & ~complete):
        local = np.flatnonzero(observed[idx])
        for axis in range(3):
            acc[idx, :, axis] = np.interp(np.arange(WIDTH), local, acc[idx, local, axis])
    valid &= (ids >= 0).all((1, 2)) & (np.diff(times, axis=1) > 0).all(1)
    rms = np.sqrt(np.mean(np.sum(acc ** 2, axis=2), axis=1))
    valid &= rms > 0
    means = context.mean(axis=1)
    for label in LABELS:
        select = valid & (labels[:, 0] == label)
        even = np.arange(0, len(select)-1, 2)
        pairs = even[select[even] & select[even + 1]]
        # Monotone within-field source indices: only boundary indices can be shared.
        shared = ids[pairs, -1] == ids[pairs+1, 0]
        equal = (means[pairs] == means[pairs+1]).all(1)
        coverage.append((person, run, label, int((a[:, -1] == label).sum()),
                         int(select.sum()), len(pairs), int(shared.any(1).sum()),
                         int(equal.sum()), int((equal & ~shared.any(1)).sum()),
                         int((complete[pairs] & complete[pairs+1]).sum()),
                         int((complete[pairs] & complete[pairs+1] & shared.any(1)).sum())))
        for first in pairs:
            for idx in (first, first+1):
                windows.append((person, run, label, idx, idx*WIDTH, idx*WIDTH+WIDTH-1))
                v = np.r_[acc[idx].mean(0), acc[idx].mean(0)/rms[idx], means[idx]]
                limits = np.stack([ids[idx, 0], ids[idx, -1]])
                pad = 15-raw.shape[1]
                features.append(np.pad(v,(0,pad)))
                sources.append(np.pad(limits,((0,0),(0,pad)),constant_values=-1))


def run_audit(path):
    windows, features, sources, coverage, seams, column_counts = [], [], [], [], [], []
    with ZipFile(path) as archive:
        for person in range(1, 5):
            for chain in (['ADL1', 'ADL2', 'ADL3', 'Drill'], ['ADL4', 'ADL5']):
                last = None
                for name in chain:
                    data = read_run(archive, person, name)
                    raw = data[:, 4:-1]
                    finite = np.isfinite(raw)
                    leading = np.where(finite.any(0), finite.argmax(0), len(raw))
                    for j, col in enumerate(columns_for(person)):
                        column_counts.append((person, name, col, len(raw), int(finite[:, j].sum())))
                        if last is not None:
                            seams.append((person, previous, name, col,
                                          int(leading[j]) if last[j] else 0))
                    last = finite.any(0) if last is None else last | finite.any(0)
                    previous = name
                    if name != 'Drill':
                        examine(data, person, int(name[-1]), windows, features, sources, coverage)
    pd.DataFrame(coverage, columns=['person','run','label','label_rows','eligible_windows',
                 'adjacent_pairs','pairs_sharing_donor','pairs_equal_context_means',
                 'equal_means_no_shared_donor','complete_acc_pairs',
                 'complete_acc_pairs_sharing_donor']).to_csv(HERE/'eligibility.csv', index=False)
    pd.DataFrame(seams, columns=['person','previous_file','next_file','column',
                 'leading_cells_with_earlier_file_donor']).to_csv(HERE/'official_seams.csv',index=False)
    pd.DataFrame(column_counts, columns=['person','file','column','rows','observed']).to_csv(
        HERE/'channel_support.csv', index=False)
    pd.DataFrame(windows, columns=['person','run','label','window','first_row','last_row']).to_csv(
        HERE/'window_index.csv',index=False)
    np.savez_compressed(HERE/'window_features.npz', features=np.asarray(features),
                        source_limits=np.asarray(sources,dtype=np.int32))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    run_audit(parser.parse_args().archive)
