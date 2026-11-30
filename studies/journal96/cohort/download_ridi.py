"""Fetch public RIDI release archive using HTTP byte ranges."""
import io
from pathlib import Path
import zipfile
import csv
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from threading import local
import time
import requests

URL = "https://dl.dropboxusercontent.com/s/9zzaj3h3u4bta23/ridi_data_publish_v2.zip"
ROOT = Path(__file__).resolve().parents[3]


class RemoteZipFile(io.RawIOBase):
    def __init__(self, url):
        self.session = requests.Session()
        self.url = url
        r = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=30)
        r.raise_for_status()
        self.download_url = url
        self.length = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.length) + offset
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.length, self.pos+size)
        if end <= self.pos:
            return b""
        response = self.session.get(self.download_url, headers={"Range": f"bytes={self.pos}-{end-1}"}, timeout=45)
        response.raise_for_status()
        if response.status_code != 206 or not response.headers["Content-Range"].startswith(f"bytes {self.pos}-{end-1}/"):
            raise IOError("Incorrect response range: " + str(response.headers.get("Content-Range")))
        self.pos = end
        return response.content


DEST = ROOT / "data/RIDI_v2_raw"
TLOCAL = local()


def download_record(item):
    name, files, spans = item
    out = DEST / name
    out.mkdir(exist_ok=True,parents=True)
    if all((out / key).is_file() and (out / key).stat().st_size == info.file_size for key,info in files.items()):
        return name
    if not hasattr(TLOCAL, "session"):
        TLOCAL.session=requests.Session()
    lo=min(i.header_offset for i in files.values())
    hi=max(spans[i.header_offset] for i in files.values())
    for attempt in range(4):
        try:
            r=TLOCAL.session.get(URL,headers={"Range":f"bytes={lo}-{hi-1}"},timeout=55)
            r.raise_for_status()
            if len(r.content)!=hi-lo or not r.headers["Content-Range"].startswith(f"bytes {lo}-{hi-1}/"):
                raise IOError("Unexpected byte range")
            break
        except (requests.RequestException, IOError):
            if attempt==3:
                raise
            time.sleep(attempt+1)
    for key,info in files.items():
        start=info.header_offset-lo
        assert r.content[start:start+4]==b'PK\x03\x04'
        n,e=struct.unpack_from('<HH',r.content,start+26)
        data_start=start+30+n+e
        compressed=r.content[data_start:data_start+info.compress_size]
        data=zlib.decompress(compressed,-15) if info.compress_type==8 else compressed
        if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:
            raise IOError(f"ZIP integrity failure {name}/{key}")
        (out/key).write_bytes(data)
    return name


def main():
    with zipfile.ZipFile(RemoteZipFile(URL)) as z:
        desc=z.infolist()
    spans={a.header_offset:b.header_offset for a,b in zip(desc,desc[1:])}
    files={}
    for i in desc:
        m=re.fullmatch(r"data_publish_v2/([^/]+)/(gyro|linacce|acce)\.txt",i.filename)
        if m:
            files.setdefault(m[1],{})
            if m[2] in {"gyro","linacce"}:
                files[m[1]][m[2]+".txt"]=i
    assert all(set(v)=={"linacce.txt","gyro.txt"} for v in files.values())
    manifest=Path(__file__).with_name("archive_records.csv")
    with manifest.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["record","linacce_bytes","gyro_bytes"])
        for n,fs in sorted(files.items()):
            w.writerow([n,fs["linacce.txt"].file_size,fs["gyro.txt"].file_size])
    print("Entire release:", len(files), "recordings", sorted(files)[:4], flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for j,record in enumerate(pool.map(download_record,[(n,fs,spans) for n,fs in sorted(files.items())]),1):
            if j==1 or j%10==0 or j==len(files):
                print("Downloaded",j,record,flush=True)


if __name__ == "__main__":
    main()
