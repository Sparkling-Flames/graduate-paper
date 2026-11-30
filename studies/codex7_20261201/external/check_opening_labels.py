"""Post-score descriptive check of label coverage on the already fixed SHL intervals."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from zipfile import ZipFile, LZMADecompressor
import struct
import numpy as np
import pandas as pd
from download import DATA, HERE, SIZES, fetch


def sample(item):
    (who,day),group=item
    part=int(who[-1])
    member=f"SHLDataset_preview_v1/{who}/{day}/Label.txt"
    with ZipFile(DATA/f"part{part}.tail") as z:
        e=z.getinfo(member)
    off=e.header_offset+SIZES[part-1]-65536
    stamp=np.array(group.first_unix_ms+1000*group.start_time_s).round().astype(np.int64)
    stop=stamp.max()+96000
    with fetch(part,off,off+e.compress_size+1023) as r:
        blocks=r.iter_content(4096)
        first=next(blocks)
        n,x=struct.unpack_from("<HH",first,26)
        assert first[30:30+n].decode()==member
        dec=LZMADecompressor()
        data=bytearray(dec.decompress(first[30+n+x:]))
        while True:
            text=data[:data.rfind(b"\n")+1]
            label=pd.read_csv(BytesIO(text),sep=r"\s+",usecols=[0,1],header=None)
            if label.iloc[-1,0]>=stop:
                break
            data.extend(dec.decompress(next(blocks)))
    out=[]
    for record, start in zip(group.record,stamp):
        core=label.loc[(label[0]>=start)&(label[0]<start+96000)]
        assert len(core)==9600
        counts=core[1].value_counts()
        out.append(dict(record=record,**{f"coarse_{i}":int(counts.get(i,0)) for i in range(9)}))
    return out


if __name__=="__main__":
    audit=pd.read_csv(HERE/"source_audit.csv",dtype={"day":str})
    clock=pd.read_csv(HERE/"results/recordings.csv")[["record","start_time_s"]]
    groups=list(audit.merge(clock,on="record").groupby(["person","day"]))
    with ThreadPoolExecutor(6) as pool:
        out=pd.DataFrame([r for arr in pool.map(sample,groups) for r in arr])
    out.to_csv(HERE/"opening_labels.csv",index=False)
    print(out.sum(numeric_only=True))
