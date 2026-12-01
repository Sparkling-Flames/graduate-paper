"""Compare heart rate on repeated five-floor stair tasks in the PAMAP2 protocol."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COLS = [0, 1, 2, 38, 39, 40]  # timestamp, activity, HR and ankle high-range accelerometer


def evaluate(archive):
    inventory, measurements, timing_checks, all_pairs = [], [], [], []
    with ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if "/Protocol/" in n and n.endswith(".dat")):
            subject = Path(name).stem
            with z.open(name) as stream:
                x = pd.read_csv(stream, sep=r"\s+", header=None, usecols=COLS)
            x.columns = ["t", "label", "hr", "x", "y", "z"]
            x["mag"] = np.linalg.norm(x[["x", "y", "z"]], axis=1)
            labels = x.label
            bouts = []
            for _, block in x.groupby((labels.ne(labels.shift()) | x.t.diff().gt(.5)).cumsum()):
                act = int(block.label.iloc[0])
                if act not in [12, 13]:
                    continue
                start, end = block.t.iloc[[0,-1]]
                inventory.append((subject, act, start, end, end-start, block.hr.notna().sum()))
                if end-start >= 20:
                    bouts.append((act,start,end,block))
            for left, right in zip(bouts, bouts[1:]):
                if (left[0], right[0]) == (12, 13):
                    all_pairs.append(dict(subject=subject, ascent_start=left[1],
                        interval=right[1]-left[2], ascent_hr=left[3].hr.median(),
                        descent_hr=right[3].hr.median()))
            if [r[0] for r in bouts] != [12,13,12,13]:
                continue
            for i,(act,start,end,b) in enumerate(bouts):
                matched_length = int(min(r[2]-r[1] for r in bouts))
                matched = b[b.t < start + matched_length]
                timing_checks.append(dict(subject=subject, activity=act, repeat=i//2+1,
                    matched_seconds=matched_length, matched_hr=matched.hr.median(),
                    last_matched10=matched[matched.t >= start+matched_length-10].hr.median(),
                    seconds30_40=b.loc[(b.t >= start+30) & (b.t < start+40), "hr"].median()))
                for span in [8,10,12]:
                    first = b[b.t < start+span]
                    last = b[b.t > end-span]
                    measurements.append(dict(subject=subject,activity=act,repeat=i//2+1,
                        seconds=span, duration=end-start, gap_from_previous_stair=start-bouts[i-1][2] if i else np.nan,
                        first_hr=first.hr.median(), last_hr=last.hr.median(), whole_hr=b.hr.median(),
                        first_hr_n=first.hr.count(), last_hr_n=last.hr.count(),
                        first_ankle_sd=first.mag.std(), whole_ankle_sd=b.mag.std()))
    pd.DataFrame(inventory,columns=["subject","activity","start","end","duration","hr_samples"]).to_csv(
        HERE/"stair_bouts.csv",index=False)
    pd.DataFrame(timing_checks).to_csv(HERE/"duration_controls.csv",index=False)
    pd.DataFrame(all_pairs).to_csv(HERE/"all_up_down.csv",index=False)
    m=pd.DataFrame(measurements)
    m.to_csv(HERE/"paired_bouts.csv",index=False)
    if not m.empty:
        z=m[m.seconds==10].pivot(index="subject",columns=["activity","repeat"],values=["first_hr","last_hr","gap_from_previous_stair","duration","first_ankle_sd"])
        print(z.round(1).to_string())
    print("All stair bouts >=20s",[(s,[a for p,a,_,_,duration,_ in inventory if p==s and duration>=20]) for s in sorted(set(r[0] for r in inventory))])


if __name__=="__main__":
    evaluate(sys.argv[1])
