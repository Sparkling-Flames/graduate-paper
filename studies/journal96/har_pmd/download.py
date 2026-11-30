"""Resume validated byte ranges from the pinned official Zenodo HAR-PMD release."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from zipfile import ZipFile
import requests

DATA = Path(__file__).resolve().parents[3] / "data"
TARGET = DATA / "HAR_PMD.zip"
PARTS = DATA / "HAR_PMD_chunks"
URL = "https://zenodo.org/api/records/7939223/files/data_publish.zip/content"
SIZE = 7_288_182_191
CHUNK = 32 * 1024**2
COUNT = (SIZE + CHUNK - 1) // CHUNK


def fetch(part):
    start = part * CHUNK
    end = min(start + CHUNK, SIZE) - 1
    path = PARTS / f"{part:04}.bin"
    if path.exists() and path.stat().st_size == end - start + 1:
        return
    tmp = path.with_suffix(".partial")
    for attempt in range(8):
        try:
            with requests.get(URL, params={"range": f"{start}-{end}"},
                              headers={"Range": f"bytes={start}-{end}"},
                              stream=True, timeout=(25, 90)) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError(f"Unverified range {part}: {response.headers}")
                with tmp.open("wb") as out:
                    for block in response.iter_content(1024**2):
                        out.write(block)
            if tmp.stat().st_size != end - start + 1:
                raise ValueError(f"Short range {part}")
            tmp.replace(path)
            return
        except (OSError, ValueError, requests.RequestException) as exc:
            if attempt == 7:
                raise
            print(f"range {part} retry: {exc}", flush=True)
            sleep(min(60, 3 * 2**attempt))


if __name__ == "__main__":
    if TARGET.is_file() and TARGET.stat().st_size == SIZE:
        with ZipFile(TARGET) as archive:
            print(f"{len(archive.infolist())} existing archive entries")
    else:
        PARTS.mkdir(exist_ok=True, parents=True)
        order = [COUNT-1, 0, *range(1, COUNT-1)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for index, _ in enumerate(pool.map(fetch, order), 1):
                if index % 10 == 0:
                    print(f"{index}/{COUNT} ranges", flush=True)
        tmp = TARGET.with_suffix(".assembling")
        with tmp.open("wb") as output:
            for index in range(COUNT):
                output.write((PARTS / f"{index:04}.bin").read_bytes())
        assert tmp.stat().st_size == SIZE
        with ZipFile(tmp) as archive:
            print(f"{len(archive.infolist())} archive entries", flush=True)
        tmp.replace(TARGET)
        for index in range(COUNT):
            (PARTS / f"{index:04}.bin").unlink()
        PARTS.rmdir()
