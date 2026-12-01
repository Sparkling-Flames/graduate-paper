"""Recheck wearable AVI prefix against full STime before evaluating labels.

Uses only ZIP metadata, a bounded range of each AVI member, and timestamp files.
No classifier, activity labels, or signal statistics influence eligibility.
"""
from pathlib import Path
import argparse,json,re,struct,zlib
from concurrent.futures import ThreadPoolExecutor
import requests

HERE=Path(__file__).resolve().parent

def check(manifest_path):
    meta=json.loads(manifest_path.read_text())
    entry=next(e for e in meta['Video_inventory'] if re.search(r'7150991-\d+\.avi$',e['name']))
    source=next(s['url'] for s in meta['sources'] if s['name']=='STime7150991-time-synch.txt')
    offset=entry['offset'];end=min(offset+131071,offset+entry['compressed']+4095)
    response=requests.get(source,headers={'Range':f'bytes={offset}-{end}'},timeout=60)
    response.raise_for_status()
    if response.status_code!=206:raise ValueError(f'Range request not honored: {source}')
    header_range=response.headers.get('Content-Range','')
    if not header_range.startswith(f'bytes {offset}-'):raise ValueError(header_range)
    raw=response.content
    h=struct.unpack_from('<4s5H3L2H',raw,0)
    if h[0]!=b'PK\x03\x04':raise ValueError('Invalid ZIP local header')
    name=raw[30:30+h[-2]].decode()
    if name!=entry['name']:raise ValueError('Unexpected ZIP member')
    start=30+h[-2]+h[-1];payload=raw[start:]
    if h[3]==8:data=zlib.decompressobj(-15).decompress(payload,4096)
    elif h[3]==0:data=payload[:4096]
    else:raise ValueError(f'Unknown ZIP compression {h[3]}')
    if data[:4]!=b'RIFF' or data[8:12]!=b'AVI ':raise ValueError('Not an AVI header')
    a=data.index(b'avih');v=struct.unpack_from('<14I',data,a+8)
    initial=int(re.search(r'-(\d+)\.avi$',name)[1]);frames=v[4]
    lines=(manifest_path.parent/'STime7150991-time-synch.txt').read_text().splitlines()
    ids=[int(re.match(r'Frame:(\d+)',line)[1]) for line in lines]
    if ids!=list(range(1,len(lines)+1)):raise ValueError('STime frame indices are not consecutive')
    return dict(person=meta['person'],video=name,frames=frames,fps=1e6/v[0],width=v[8],height=v[9],initial=initial,timestamps=len(lines),consistent=(len(lines)==frames+initial))

def main():
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('--jobs',type=int,default=4);p.add_argument('--output',type=Path,default=HERE/'video_header_check.json');args=p.parse_args()
    manifests=sorted(args.cache.glob('S*/manifest.json'))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:rows=list(pool.map(check,manifests))
    args.output.write_text(json.dumps(rows,indent=2)+'\n')
    print(f'{sum(r["consistent"] for r in rows)}/{len(rows)} video/filename/STime triples consistent')
    for r in rows:
        if not r['consistent']:print('EXCLUDE BEFORE SCORING:',r['person'],'frames',r['frames'],'prefix',r['initial'],'timestamps',r['timestamps'])
if __name__=='__main__':main()
