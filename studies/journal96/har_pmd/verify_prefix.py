"""Check first/ZIP64 members against their complete official CSVs, without scoring."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import csv
import zlib
import numpy as np
import pandas as pd
from openings import COLS, DATA, HERE, blocks_from, local_header, roster


def check(row):
    e = row["entry"]
    # Local header may differ from the central header. Bound name and extra bytes separately.
    raw = b"".join(blocks_from(e.header_offset, e.header_offset+e.compress_size+4095))
    header = local_header(raw, e)
    full = zlib.decompress(raw[header:header+e.compress_size], -15)
    assert len(full) == e.file_size and zlib.crc32(full) & 0xffffffff == e.CRC
    with np.load(DATA/(row["record"]+".npz")) as loaded:
        prefix = loaded["values"]
    frame = pd.read_csv(BytesIO(full), usecols=COLS)[COLS].to_numpy(np.float64)
    assert np.array_equal(prefix, frame[:len(prefix)], equal_nan=True)
    return dict(record=row["record"], header_offset=e.header_offset, file_bytes=len(full),
                full_rows=len(frame), verified_rows=len(prefix), full_start_s=frame[0,0],
                full_end_s=frame[-1,0], all_prefix_values_identical=True)


if __name__ == "__main__":
    rows = sorted(roster(),key=lambda r:r["entry"].header_offset)
    selected=[rows[0],next(r for r in rows if r["entry"].header_offset>=2**32)]
    with ThreadPoolExecutor(2) as pool:
        output=list(pool.map(check,selected))
    with (HERE/"verified_full_members.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
    print(output)
