"""Check exact ordered AP payload equality without publishing identifiers."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from orthogonal import configure, matched_indices


def run(repo, cache, out):
    configure(repo, cache, out)
    meta = pd.read_pickle(cache / "private_meta.pkl")
    _, target, other = matched_indices(meta)
    donor = meta.donor.to_numpy().astype(int)
    raw = {}
    duplicate_rows = 0
    with ZipFile(cache / "val.zip") as archive:
        for line in archive.open("WiFi.txt"):
            if not line.strip(b"\x00\r\n"):
                continue
            fields = line.decode().rstrip("\r\n").split(";")
            second = int(np.rint(int(fields[0]) / 1000))
            value = tuple(tuple(fields[j:j + 5]) for j in range(4, len(fields), 5))
            assert len(value) == int(fields[3])
            raw[second] = value
            duplicate_rows += int(len(set(value)) != len(value))
    pairs = list(zip(donor[target], donor[other]))
    result = {
        "equidistant_targets": len(target),
        "identical_ordered_full_ap_payload": sum(raw[a] == raw[b] for a, b in pairs),
        "identical_sorted_multiset_payload": sum(tuple(sorted(raw[a])) == tuple(sorted(raw[b])) for a, b in pairs),
        "identical_ap_set_payload": sum(set(raw[a]) == set(raw[b]) for a, b in pairs),
        "wifi_rows_with_duplicated_identical_ap_tuple": duplicate_rows,
    }
    (out / "raw_payload_check.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.repo.resolve(), args.cache.resolve(), args.out.resolve())
