"""Apply the new abstention policy retrospectively to the previous comparison's identical batches."""
import numpy as np
import pandas as pd
from evaluate import HERE, source, decisions, G
from review_controls import batches


def compare_previous():
    ref,_ = source()
    rows=[]
    for label,x,native_factor in batches():
        for encoding,scale,correct in [("SI",native_factor,"keep"),("g",native_factor/G,"convert")]:
            y=x.copy()
            y[:,:3]*=scale
            for row in decisions(y,ref,encoding,correct):
                rows.append(dict(domain=label,**row))
    d=pd.DataFrame(rows)
    out=d.groupby(["domain","policy","method","encoding"]).agg(batches=("right","size"),automatic=("auto","sum"),
                                                                   wrong=("wrong","sum"),correct=("right","sum")).reset_index()
    out.to_csv(HERE/"retrospective.csv",index=False)
    print(out.query("domain=='HHAR_reordered_first32' and policy=='selective'").to_string(index=False))


if __name__=="__main__":
    compare_previous()
