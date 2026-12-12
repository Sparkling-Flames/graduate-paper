"""Review control: locate HAPT samples by the baseline-view gyro values alone."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
KEYS = ["serial", "user", "activity code", "window", "split"]
GYRO = [f"gyro-{a}-{i}" for a in "xyz" for i in range(150)]


def triples(samples):
    # Quantization absorbs text/CSV floating point round-off.
    ints = np.rint(samples * 1e7).astype(np.int64)
    return np.ascontiguousarray(ints).view("V24").ravel()


def fill_adjacent(pos, matched, candidates):
    """Resolve a repeated value only when one proposed neighbour continues a run."""
    pos, matched = pos.copy(), matched.copy()
    while True:
        changes = []
        for j in np.flatnonzero(~matched):
            guesses = set()
            if j and matched[j-1]:
                guesses.add(pos[j-1]+1)
            if j+1 < len(pos) and matched[j+1]:
                guesses.add(pos[j+1]-1)
            supported = guesses.intersection(candidates[j])
            if len(supported) == 1:
                changes.append((j, supported.pop()))
        if not changes:
            return pos, matched
        for j, value in changes:
            pos[j], matched[j] = value, True


def main():
    views = []
    with ZipFile(DATA / "DAGHAR_baseline.zip") as z:
        for split in ("train", "validation", "test"):
            name, = [n for n in z.namelist() if n.endswith(f"UCI/{split}.csv")]
            with z.open(name) as f:
                views.append(pd.read_csv(f, usecols=lambda c: c in GYRO or c in KEYS).assign(split=split))
    # The published index, the original activity annotations and the audit's
    # source intervals are unavailable to the lookup. Compare only afterwards.
    rows = []
    with ZipFile(DATA / "HAPT_source.zip") as z:
        for (serial, user), group in pd.concat(views).groupby(["serial", "user"]):
            record = f"gyro_exp{int(serial):02}_user{int(user):02}.txt"
            with z.open("RawData/" + record) as f:
                raw = triples(np.loadtxt(f))
            order = np.argsort(raw)
            bank = raw[order]
            query = group[GYRO].to_numpy().reshape(-1, 3, 150).transpose(0, 2, 1)
            keys = triples(query)
            lo, hi = bank.searchsorted(keys), bank.searchsorted(keys, side="right")
            unique = (hi - lo == 1).reshape(-1, 150)
            positions = order[np.minimum(lo, len(order) - 1)].reshape(-1, 150)
            for i, (meta, mask, pos) in enumerate(zip(group[KEYS].to_dict("records"), unique, positions)):
                candidates = {j: order[lo[i*150+j]:hi[i*150+j]] for j in np.flatnonzero(~mask)}
                nearby, filled = fill_adjacent(pos, mask, candidates)
                rows.append(dict(**meta, record=record, unique=int(mask.sum()), pos=pos, mask=mask,
                                 nearby=nearby, filled=filled))
    decoded = pd.DataFrame(rows).rename(columns={"activity code": "activity"})
    truth = pd.read_csv(HERE / "source_windows_v2.csv.gz").query("dataset == 'UCI'")
    scored = decoded.merge(truth, on=["record", "user", "activity", "window", "split"], validate="one_to_one")
    assert len(scored) == len(decoded) == len(truth)
    correct, adjacent, assigned = [], [], []
    for r in scored.itertuples():
        intervals = [tuple(map(int, pair.split("-"))) for pair in r.source_intervals_inclusive.split("|")]
        target = np.concatenate([np.arange(a, b+1) for a, b in intervals])
        correct.append(int(np.count_nonzero((target == r.pos) & r.mask)))
        adjacent.append(int(np.count_nonzero((target == r.nearby) & r.filled)))
        assigned.append(int(r.filled.sum()))
    scored["correct"] = correct
    scored["adjacent"] = adjacent
    scored["assigned"] = assigned
    print(scored.groupby("pieces").agg(windows=("correct","size"), samples_unique=("unique","sum"),
          samples_correct=("correct","sum"), windows_exact=("correct", lambda v: (v == 150).sum()),
          adjacent_assigned=("assigned","sum"), adjacent_correct=("adjacent","sum"),
          adjacent_windows_exact=("adjacent",lambda v: (v == 150).sum())).to_string())


if __name__ == "__main__":
    main()
