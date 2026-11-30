"""Read each SHL Motion member in order from its official independent ZIP archive."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile, LZMADecompressor
import csv
import struct
import time
import zlib

import numpy as np
import pandas as pd
import requests
from records import DATA, HERE

BASE="http://www.shl-dataset.org/wp-content/uploads/release_SHLDataset_preview_v1/SHLDataset_preview_v1_part"
SIZES=[2897265364,2498178215,2281498329]
# Zero-based positions from the original distribution's doc_dataset.pdf p.3.
COLS=[0,17,18,19,4,5,6,14,15,16]


def fetch(part,start,end):
    r=requests.get(f"{BASE}{part}.zip",headers={"Range":f"bytes={start}-{end}"},
                   stream=True,timeout=(12,45))
    if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZES[part-1]}":
        r.close()
        raise IOError(f"Range mismatch part {part} at {start}")
    return r


def roster(part):
    size=SIZES[part-1]
    path=DATA/f"part{part}.tail"
    if not path.is_file():
        with fetch(part,size-65536,size-1) as r:
            path.write_bytes(r.content)
    with ZipFile(BytesIO(path.read_bytes())) as z:
        matched=[]
        for e in z.infolist():
            p=PurePosixPath(e.filename)
            if not p.name.endswith("_Motion.txt"):
                continue
            _,person,day,name=p.parts
            pose=name.split("_")[0]
            matched.append(dict(record=f"{person}_{day}_{pose}",person=person,day=day,
                                position=pose,part=part,member=e.filename,offset=e.header_offset+size-65536,
                                compressed=e.compress_size,uncompressed=e.file_size,crc=e.CRC,method=e.compress_type))
        assert len(matched)==12
        return matched


def fill(row):
    dest=DATA/(row["record"]+".npz")
    if dest.is_file():
        return
    assert row["method"]==14
    start=row["offset"]
    with fetch(row["part"],start,start+row["compressed"]+1023) as r:
        blocks=r.iter_content(32768)
        initial=next(blocks)
        n,x=struct.unpack_from("<HH",initial,26)
        assert initial[:4]==b"PK\x03\x04" and initial[30:30+n].decode()==row["member"]
        head=30+n+x
        dec=LZMADecompressor()
        remaining=row["compressed"]
        carry=b""
        pieces=[]
        last_ok_index=None
        last_t=None
        consumed=0
        raw_size=0
        crc=0
        block=initial[head:]
        while remaining:
            block=block[:remaining]
            remaining-=len(block)
            consumed+=len(block)
            out=dec.decompress(block)
            raw_size+=len(out)
            crc=zlib.crc32(out,crc)
            buf=carry+out
            end=buf.rfind(b"\n")+1 if remaining else len(buf)
            carry=buf[end:]
            if end:
                df=pd.read_csv(BytesIO(buf[:end]),sep=r"\s+",header=None,usecols=COLS)
                a=df[COLS].to_numpy(np.float64)
                pieces.append(a)
                good=np.flatnonzero(np.isfinite(a[:,:7]).all(axis=1))
                if len(good):
                    t=a[good,0]
                    cuts=(np.diff(good)!=1)|(np.diff(t)<=0)|(np.diff(t)>150.000001)
                    starts=np.r_[0,np.flatnonzero(cuts)+1];ends=np.r_[starts[1:]-1,len(good)-1]
                    begin=t[starts].copy()
                    if good[0]==0 and last_t is not None and 0<t[0]-last_t<=150.000001:
                        begin[0]=last_ok_index
                    if np.max(t[ends]-begin)>=96000:
                        break
                    last_ok_index=begin[-1]
                    last_t=t[-1] if good[-1]==len(a)-1 else None
                else:
                    last_t=None
            if remaining:
                block=next(blocks)
        if not remaining:
            assert raw_size==row["uncompressed"] and crc & 0xffffffff==row["crc"]
    tmp=dest.with_suffix(".writing.npz")
    np.savez_compressed(tmp,values=np.concatenate(pieces),source_bytes=head+consumed,complete=not remaining)
    tmp.replace(dest)


def run(row):
    for attempt in range(4):
        try:
            fill(row)
            print(row["record"],flush=True)
            return
        except (OSError,requests.RequestException) as error:
            if attempt==3:
                raise
            print("retry",row["record"],str(error),flush=True)
            time.sleep(2**attempt)


if __name__=="__main__":
    DATA.mkdir(exist_ok=True,parents=True)
    rows=[r for part in (1,2,3) for r in roster(part)]
    with (HERE/"members.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(run,rows))
