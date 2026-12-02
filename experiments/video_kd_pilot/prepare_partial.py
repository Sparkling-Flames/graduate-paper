"""Decode the matched RLVS IDs wholly present in a frozen local ZIP prefix."""
import argparse
import io
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import av
import numpy as np
import pandas as pd

from prepare import DATA, FRAMES, SIDE, decode, entries

FROZEN_BYTES = 1_616_441_344
OUT = DATA / "rlvs_staging"


def select(source, directory, limit):
    tail = directory.read_bytes()
    eocd = struct.unpack_from("<4s4H2IH", tail, tail.rindex(b"PK\x05\x06"))
    cd_length, cd_start = eocd[5:7]
    assert tail[:4] == b"PK\x01\x02" and len(tail) == cd_length + 22 + eocd[-1]
    if source.stat().st_size < limit:
        raise ValueError("Source is shorter than the frozen prefix")
    available = [{}, {}]
    with ZipFile(io.BytesIO(tail)) as listing, source.open("rb") as fp:
        all_records = entries(listing, "rlvs")
        assert len(all_records) == 2000 and all(r["archive_copies"] == 2 for r in all_records)
        for rec in all_records:
            info = listing.getinfo(rec["entry"])
            offset = cd_start + info.header_offset
            if offset + 30 > limit:
                continue
            fp.seek(offset)
            header = fp.read(30)
            assert header[:4] == b"PK\x03\x04"
            name_length, extra_length = struct.unpack_from("<HH", header, 26)
            start = offset + 30 + name_length + extra_length
            if start + info.compress_size > limit:
                continue
            assert fp.read(name_length).decode() == rec["entry"]
            assert info.compress_type in (ZIP_DEFLATED, ZIP_STORED)
            rec.update(payload_start=start, compressed_bytes=info.compress_size, compression=info.compress_type)
            available[rec["label"]][rec["number"]] = rec
    ids = sorted(available[0].keys() & available[1].keys())
    selected = [group[i] for group in available for i in ids]
    return selected, dict(prefix_bytes=limit, central_directory_start=cd_start, original_zip_entries=eocd[4],
        canonical_total_by_label=[1000, 1000], fully_available_by_label=[len(g) for g in available],
        matched_id_count=len(ids), matched_ids=ids,
        selection="Both classes must have a complete ZIP member for the same integer filename suffix. "
                  "Matching IDs select files; they do not identify the same scene or person.")


def main(source, directory, limit):
    selected, receipt = select(source, directory, limit)
    print("available", receipt["fully_available_by_label"], "matched/class", receipt["matched_id_count"], flush=True)
    if not selected:
        raise ValueError("No complete positive/negative ID pairs")
    OUT.mkdir(parents=True, exist_ok=True)
    frames = np.zeros((len(selected), FRAMES, SIDE, SIDE, 3), dtype=np.uint8)

    def decode_member(item):
        i, rec = item
        with source.open("rb") as fp:
            fp.seek(rec["payload_start"])
            payload = fp.read(rec["compressed_bytes"])
        assert len(payload) == rec["compressed_bytes"]
        blob = zlib.decompress(payload, -15) if rec["compression"] == ZIP_DEFLATED else payload
        if len(blob) != rec["bytes"] or zlib.crc32(blob) != rec["crc"]:
            raise IOError(f"Damaged ZIP member: {rec['entry']}")
        try:
            frames[i], metadata = decode(blob)
            rec.update(metadata, status="decoded")
        except (av.FFmpegError, ValueError, KeyError) as exc:
            rec.update(status="decode_failed", error=str(exc))
        rec["index"] = i

    with ThreadPoolExecutor(max_workers=5) as executor:
        for count, _ in enumerate(executor.map(decode_member, enumerate(selected)), 1):
            if count % 200 == 0:
                print(count, "/", len(selected), flush=True)
    # Keep both sides only if decoding actually yielded two usable clips for the ID.
    df = pd.DataFrame(selected).drop(columns=["crc", "compression"])
    success = df[df.status == "decoded"].groupby("number").size()
    df = df[df.number.isin(success[success == 2].index)].copy()
    indices = df["index"].to_numpy()
    df["index"] = np.arange(len(df))
    receipt.update(decoded_by_label=df.label.value_counts().sort_index().tolist(),
                   excluded_ids_after_decode=sorted(set(receipt["matched_ids"]) - set(df.number)),
                   compressed_archive_read="Canonical tree only", decode_library=f"PyAV {av.__version__}")
    assert df.groupby("number").label.nunique().eq(2).all()
    assert len(df) == 2 * (receipt["matched_id_count"] - len(receipt["excluded_ids_after_decode"]))
    np.save(OUT / "rlvs_rgb.npy", frames[indices])
    df.to_csv(OUT / "rlvs_clips.csv", index=False)
    (OUT / "prefix_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("decoded", receipt["decoded_by_label"], "excluded", receipt["excluded_ids_after_decode"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DATA / "rlvs.zip.part")
    p.add_argument("--directory", type=Path, default=DATA / "rlvs_directory.bin")
    p.add_argument("--limit-bytes", type=int, default=FROZEN_BYTES)
    args = p.parse_args()
    main(args.source, args.directory, args.limit_bytes)
