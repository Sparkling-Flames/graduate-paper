"""Measure which phases the low-level labels actually make observable in complete events."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "journal_discovery_20261202" / "action_objects"))
from reversal import OBJECTS


def count(archive):
    rows = []
    with ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if "-ADL" in n and n.endswith(".dat")):
            left, left_obj, right, right_obj, mid = np.loadtxt(z.open(name), usecols=range(245, 250), dtype=int).T
            edges = np.r_[0, np.flatnonzero(np.diff(mid)) + 1, len(mid)]
            for lo, hi in zip(edges, edges[1:]):
                verb, obj = divmod(int(mid[lo]), 1000)
                if verb not in [404, 406] or obj not in OBJECTS:
                    continue
                principal = before = after = complete = False
                for arm, item, offset in [(left, left_obj, 200), (right, right_obj, 0)]:
                    verb_track = arm[lo:hi] + offset
                    same_object = item[lo:hi] + offset == obj
                    main_at = np.flatnonzero(same_object & (verb_track == verb))
                    if len(main_at) == 0:
                        continue
                    principal = True
                    reach_before = np.any((verb_track == 405)[:main_at[0]] & same_object[:main_at[0]])
                    release_after = np.any((verb_track == 412)[main_at[-1] + 1:] & same_object[main_at[-1] + 1:])
                    before |= reach_before
                    after |= release_after
                    complete |= (reach_before and release_after)
                rows.append((Path(name).stem, int(lo), int(hi), OBJECTS[obj][0], int(verb == 404),
                             principal, before, after, complete))
    df = pd.DataFrame(rows, columns=["recording", "start", "end_exclusive", "fixture", "is_close", "main",
                                     "reach_before", "release_after", "same_arm_three_phases"])
    assert df.recording.nunique() == 20 and len(df) == 844
    df.to_csv(HERE / "phase_availability.csv", index=False)
    print(df.groupby("is_close")[["main", "reach_before", "release_after", "same_arm_three_phases"]].agg(["sum", "size"]))


if __name__ == "__main__":
    count(Path(sys.argv[1]))
