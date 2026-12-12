"""Reconstruct the existing cohort and retrieve selected official raw members only."""
import argparse
import hashlib
import json
import struct
import sys
import zlib
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import local
from types import SimpleNamespace

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'studies/imu_intake_audit/extrasensory'))
from samples import BASE


def range_read(s, url, span):
    r=s.get(url,headers={'Range':'bytes='+span},timeout=(15,90))
    r.raise_for_status()
    assert r.status_code==206
    return r.content


def read_directory(s, cache):
    # Parse ZIP64 explicitly: Python 3.12 rejects a central-directory-only ZIP
    # whose locator still points at its original multi-gigabyte offset.
    path=cache/'raw_acc.directory'
    if not path.exists():
        tail=range_read(s,BASE+'raw_acc.zip','-256')
        footer=struct.unpack_from('<4sQ2H2L4Q',tail,tail.rindex(b'PK\x06\x06'))
        data=range_read(s,BASE+'raw_acc.zip',str(footer[-1])+'-')
        assert len(data)==footer[-2]+98
        path.write_bytes(data)
    b=path.read_bytes(); pos=0; entries={}
    while b[pos:pos+4]==b'PK\x01\x02':
        h=struct.unpack_from('<4s6H3L5H2L',b,pos)
        method,crc,csize,usize=h[4],h[7],h[8],h[9]
        n,e,comment,disk,offset=h[10],h[11],h[12],h[13],h[16]
        name=b[pos+46:pos+46+n].decode()
        extra=b[pos+46+n:pos+46+n+e]; cursor=0
        while cursor+4<=len(extra):
            kind,length=struct.unpack_from('<HH',extra,cursor)
            payload=extra[cursor+4:cursor+4+length]
            if kind==1:
                j=0
                if usize==0xffffffff: usize=struct.unpack_from('<Q',payload,j)[0]; j+=8
                if csize==0xffffffff: csize=struct.unpack_from('<Q',payload,j)[0]; j+=8
                if offset==0xffffffff: offset=struct.unpack_from('<Q',payload,j)[0]; j+=8
            cursor+=4+length
        parts=name.split('/')
        if not name.endswith('/'):
            ts=re.match(r'(\d+)',parts[-1])
            assert ts is not None
            key=(parts[-2],int(ts[1])); assert key not in entries
            entries[key]=SimpleNamespace(filename=name,header_offset=offset,compress_size=csize,
                file_size=usize,CRC=crc,compress_type=method)
        pos+=46+n+e+comment
    assert b[pos:pos+4]==b'PK\x06\x06'
    footer=struct.unpack_from('<4sQ2H2L4Q',b,pos)
    assert pos==footer[-2]
    return entries


def session():
    s = requests.Session()
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=.8,
        status_forcelist=[429, 500, 502, 503, 504])))
    return s


def run(cache):
    sample = pd.read_csv(cache / 'attoumi_sample.csv').reset_index(names='record')
    old = pd.read_csv(ROOT / 'studies/imu_next/classifier/record_support.csv')
    got = sample[['platform', 'person', 'classe', 'record']].rename(columns={'classe':'label'})
    pd.testing.assert_frame_equal(got, old[got.columns], check_dtype=False)
    (cache/'raw_acc').mkdir(exist_ok=True)
    with session() as s:
        entries = read_directory(s, cache)
    print('Cohort exactly reproduced:', len(got), 'records; ZIP index:',len(entries), flush=True)
    workers = local()
    def fetch(row):
        ent = entries[(row.uid, int(row.timestamp))]
        path = cache/'raw_acc'/f'{row.record:04}.dat'
        if path.is_file():
            raw = path.read_bytes()
        else:
            if not hasattr(workers,'s'):
                workers.s = session()
            start, end = ent.header_offset, ent.header_offset+ent.compress_size+1023
            r = workers.s.get(BASE+'raw_acc.zip', headers={'Range':f'bytes={start}-{end}'},timeout=(15,90))
            r.raise_for_status()
            assert r.status_code == 206, r.status_code
            assert r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'), r.headers
            b = r.content
            assert b[:4] == b'PK\x03\x04'
            n, extra = struct.unpack_from('<HH',b,26)
            assert b[30:30+n].decode() == ent.filename
            payload = b[30+n+extra:30+n+extra+ent.compress_size]
            raw = zlib.decompress(payload,-15) if ent.compress_type==8 else payload
            assert len(raw) == ent.file_size
            assert zlib.crc32(raw) == ent.CRC
            path.write_bytes(raw)
        assert len(raw) == ent.file_size and zlib.crc32(raw)==ent.CRC
        return dict(record=row.record, person=row.person, platform=row.platform,
                    uncompressed_bytes=len(raw), crc32=ent.CRC,sha256=hashlib.sha256(raw).hexdigest())
    rows=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(fetch,row) for row in sample.itertuples(index=False)]
        for f in as_completed(jobs):
            rows.append(f.result())
            if len(rows)%100==0:
                print('Verified',len(rows),'/',len(sample),flush=True)
    pd.DataFrame(rows).sort_values('record').to_csv(HERE/'download_manifest.csv',index=False)
    sources={}
    for name in ['features.zip','original_labels.zip','locations.zip','partition.zip',
                 'Attoumi2025_feature_extraction.ipynb','02-label_mapping_multiclass_extrasensory.ipynb']:
        p=cache/name
        sources[name]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    sources['raw_acc_url']=BASE+'raw_acc.zip'
    sources['author_commit']='6f46185013cfa568c6813e2ce55938abe7f0306b'
    (HERE/'source_provenance.json').write_text(json.dumps(sources,indent=2)+'\n')
    print('Complete',len(rows),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('cache',type=Path)
    run(ap.parse_args().cache)
