"""Cache only Hips Wi-Fi and the first two hours of acceleration and labels of each SHL Preview day."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import struct
import sys
import time
from zipfile import LZMADecompressor, ZipFile

import numpy as np
import pandas as pd
import requests

BASE="http://www.shl-dataset.org/wp-content/uploads/release_SHLDataset_preview_v1/SHLDataset_preview_v1_part"
SIZES=(2897265364,2498178215,2281498329)


def blocks(part, member, size, tail_size):
    start=member.header_offset+size-tail_size
    # Bounded requests avoid re-downloading a long stream for servers with response-size limits.
    stop=start+member.compress_size+1023
    dec=LZMADecompressor()
    remaining=member.compress_size
    offset=start
    while remaining:
        last=min(offset+4*1024**2-1,stop)
        for attempt in range(4):
            try:
                with requests.get(f"{BASE}{part}.zip",headers={"Range":f"bytes={offset}-{last}"},timeout=(15,65)) as r:
                    r.raise_for_status()
                    if r.headers.get("Content-Range")!=f"bytes {offset}-{last}/{size}":
                        raise IOError("Archive range unavailable")
                    block=r.content
                if len(block)!=last-offset+1: raise IOError("Incomplete range")
                break
            except (OSError,requests.RequestException):
                if attempt==3: raise
                time.sleep(1+attempt)
        if offset==start:
            n,x=struct.unpack_from("<HH",block,26)
            assert block[:4]==b"PK\x03\x04" and block[30:30+n].decode()==member.filename
            block=block[30+n+x:]
        block=block[:remaining]
        remaining-=len(block);offset=last+1
        yield dec.decompress(block)


def numeric(parts,cols,end=None):
    rest=b""; arrays=[]
    for raw in parts:
        raw=rest+raw
        cut=raw.rfind(b"\n")+1
        rest=raw[cut:]
        if not cut: continue
        a=pd.read_csv(BytesIO(raw[:cut]),sep=r"\s+",header=None,usecols=cols).to_numpy()
        if end is None: end=a[0,0]+7200000
        arrays.append(a[a[:,0]<end])
        if a[-1,0]>=end:break
    return np.concatenate(arrays)


def fetch(record):
    part,day,size,tlen,entries,output=record
    prefix=f"U{part}_{day}"
    filename=output/(prefix+".npz")
    if filename.exists() and (output/(prefix+"_wifi.txt")).exists():return
    def read(name):return blocks(part,entries[name],size,tlen)
    wifi=b"".join(read("Hips_WiFi.txt"))
    (output/(prefix+"_wifi.txt")).write_bytes(wifi)
    a=numeric(read("Hips_Motion.txt"),[0,1,2,3])
    y=numeric(read("Label.txt"),[0,1],a[0,0]+7200000)
    tmp=filename.with_suffix(".partial.npz")
    np.savez_compressed(tmp,t=a[:,0].astype(np.int64),acc=a[:,1:].astype(np.float32),
                        ty=y[:,0].astype(np.int64),y=y[:,1].astype(np.int16))
    tmp.replace(filename)
    print(prefix,len(a),len(y),flush=True)


def main(data):
    output=data/"SHL_natural_context"/"hips";output.mkdir(parents=True,exist_ok=True)
    todo=[]
    for part,size in enumerate(SIZES,1):
        tail=data/"SHL_preview_openings"/f"part{part}.tail"
        if not tail.exists():
            tail=output.parent/f"part{part}.tail"
            if not tail.exists():
                start=size-65536
                with requests.get(f"{BASE}{part}.zip",headers={"Range":f"bytes={start}-{size-1}"},timeout=60) as r:
                    r.raise_for_status()
                    assert r.headers.get("Content-Range")==f"bytes {start}-{size-1}/{size}"
                    tail.write_bytes(r.content)
        with ZipFile(tail) as z:
            byday={}
            for e in z.infolist():
                pp=Path(e.filename)
                if pp.name in ("Label.txt","Hips_WiFi.txt","Hips_Motion.txt"):
                    byday.setdefault(pp.parent.name,{})[pp.name]=e
        todo.extend((part,k,size,tail.stat().st_size,v,output) for k,v in byday.items())
    with ThreadPoolExecutor(6) as pool: list(pool.map(fetch,todo))


if __name__=="__main__":main(Path(sys.argv[1]))
