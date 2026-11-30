"""Empirical control preserving sensor marginals in every eight-window confidence group."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import G, decisions, opening, source
from records import records
from queue_analysis import as_count, POINTS, ranks


def run(folder):
    originals = pd.read_csv(folder / "decisions.csv").query("policy == 'forced'")
    ref, _ = source()
    rows = []
    for rec in records():
        x, _, status = opening(rec)
        if status != "eligible":
            continue
        gyros = x[:,3:].reshape(4, 8, 3, 60)
        x[:,3:] = np.roll(gyros, 4, axis=1).reshape(32, 3, 60)
        for enc, factor, correct in [("SI", 1., "keep"), ("g", 1/G, "convert")]:
            y = x.copy()
            y[:, :3] *= factor
            for d in decisions(y, ref, enc, correct):
                if d["policy"] == "forced":
                    rows.append(dict(record=rec["record"], person=rec["person"], **d))
    shifted = pd.DataFrame(rows)
    key = ["record", "encoding", "method"]
    unchanged = shifted[shifted.method != "paired_ratio"].merge(originals, on=key, validate="one_to_one")
    assert np.allclose(unchanged.stat_x, unchanged.stat_y, rtol=0, atol=1e-12)
    assert unchanged.agree_subgroups_x.eq(unchanged.agree_subgroups_y).all()
    tickets = originals[key[:2]].drop_duplicates().sort_values(key[:2]).copy()
    tickets["ticket"] = np.random.default_rng(917).permutation(len(tickets))
    table = []
    for kind, frame in [("aligned", originals), ("shifted", shifted)]:
        q = ranks(frame[frame.method == "paired_ratio"].merge(tickets, on=key[:2], validate="one_to_one"))
        for name, frac in POINTS.items():
            n = as_count(frac, len(q))
            a = q[q["rank"] <= n]
            table.append(dict(pairing=kind, point=name, k=n, si_auto=a.encoding.eq("SI").sum(),
                              g_auto=a.encoding.eq("g").sum(), si_wrong=(a.wrong & a.encoding.eq("SI")).sum(),
                              g_wrong=(a.wrong & a.encoding.eq("g")).sum()))
    pd.DataFrame(table).to_csv(folder / "pairing_control.csv", index=False)
    shifted[shifted.method.eq("paired_ratio")].to_csv(folder / "shifted_decisions.csv.gz", index=False)
    print(pd.DataFrame(table).query("point=='primary_13_of_17'").to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
