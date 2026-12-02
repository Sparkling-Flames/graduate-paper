"""Fetch four small, pinned official text manifests (no videos/features).

Usage: python fetch_xd_manifests.py --directory PATH
Then:  python audit_xd_manifest.py --directory PATH
"""
import argparse
import concurrent.futures
import hashlib
import pathlib
import urllib.request

COMMIT = "f846d8cfc454943ec165bd2489b71e7dc0a1064d"
EXPECTED = {
    "audio.list": "8cf666783b12f9a5a679a91f3c0a6a28f8b65a8f919172ba9e2892ca988db1d2",
    "audio_test.list": "42efb26f799c7528bd26cc579ce32ddf7ec1a18d3c0c19ff67f825d01f2dc761",
    "rgb.list": "d16a51992c298d3c78bbe10442c5ff473ecae8a143e0197e32d1c4e73537acf3",
    "rgb_test.list": "c8793a06117b0b3a90a8478185a048e98be3c96803fd28fb9136cf345af6d816",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default=str(pathlib.Path(__file__).parent))
    root = pathlib.Path(parser.parse_args().directory)
    root.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        url = f"https://raw.githubusercontent.com/Roc-Ng/XDVioDet/{COMMIT}/list/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            body = response.read()
        actual = hashlib.sha256(body).hexdigest()
        if actual != EXPECTED[name]:
            raise ValueError(f"Digest mismatch for {name}: {actual}")
        target = root / ("xd_list_" + name)
        target.write_bytes(body)
        return f"{name}: {len(body)} bytes, SHA256 verified"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(fetch, EXPECTED):
            print(result)


if __name__ == "__main__":
    main()
