"""Download only author-labelled slow, undisturbed trials from a pinned BROAD release."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data/BROAD_slow"
REV = "7e2f8189bb4a3ac91eae32c69b6bc87f08a6e2ad"


def get(session, url):
    response = session.get(url, timeout=90)
    response.raise_for_status()
    return response


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,
                      status_forcelist=[429, 500, 502, 503, 504])))
        tree = get(session, f"https://api.github.com/repos/dlaidig/broad/git/trees/{REV}?recursive=1").json()
        matches = [x for x in tree["tree"] if x["path"].startswith("data_hdf5/")
                   and "_undisturbed_slow_" in x["path"] and x["path"].endswith(".hdf5")]
        assert len(matches) == 12
        def save(row):
            dest = CACHE / Path(row["path"]).name
            if not dest.is_file() or dest.stat().st_size != row["size"]:
                data = get(session, f"https://raw.githubusercontent.com/dlaidig/broad/{REV}/{row['path']}").content
                assert len(data) == row["size"]
                dest.write_bytes(data)
            return dest.name
        with ThreadPoolExecutor(4) as pool:
            for name in pool.map(save, matches):
                print(name, flush=True)


if __name__ == "__main__":
    main()
