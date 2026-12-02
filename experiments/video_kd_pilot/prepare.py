"""Decode one representative copy of each clip in the two public archives."""
import argparse
import io
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import av
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/video_har"
RESULTS = HERE / "results"
FRAMES, SIDE = 8, 64


def entries(archive, dataset):
    records = {}
    for member in archive.infolist():
        name = PurePosixPath(member.filename)
        if name.suffix.lower() not in {".avi", ".mp4"}:
            continue
        if dataset == "hockey":
            match = re.fullmatch(r"(fi|no)(\d+)(?:mpg)?_+xvid\.avi", name.name, re.I)
            if not match:
                raise ValueError(name)
            label = int(match[1].lower() == "fi")
        else:
            match = re.fullmatch(r"(NV|V)_(\d+)\.(?:mp4|avi)", name.name, re.I)
            if not match:
                raise ValueError(name)
            label = int(match[1].upper() == "V")
            assert name.parent.name.lower() == ("violence" if label else "nonviolence")
        number = int(match[2])
        key = label, number
        if key in records:
            prior = records[key]
            if (prior["crc"], prior["bytes"]) != (member.CRC, member.file_size):
                raise ValueError(f"Conflicting contents for {name.name}")
            prior["archive_copies"] += 1
        else:
            records[key] = dict(dataset=dataset, label=label, number=number,
                clip=f"{dataset}/{name.name}", entry=member.filename, bytes=member.file_size,
                crc=member.CRC, archive_copies=1)
    return [record for _, record in sorted(records.items())]


def positions(length):
    return ((2 * np.arange(FRAMES) + 1) * length) // (2 * FRAMES)


def decode(blob):
    with av.open(io.BytesIO(blob)) as container:
        stream = container.streams.video[0]
        width, height = stream.width, stream.height
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 1
        expected = stream.frames
        sample = set(positions(expected)) if expected > 0 else set()
        chosen = {}
        length = 0
        for index, frame in enumerate(container.decode(stream)):
            length = index + 1
            if index in sample:
                chosen[index] = frame.reformat(width=SIDE, height=SIDE, format="rgb24").to_ndarray()
    if not length:
        raise ValueError("no decoded frames")
    actual = positions(length)
    if not set(actual).issubset(chosen):
        with av.open(io.BytesIO(blob)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            sample = set(actual)
            chosen = {i: f.reformat(width=SIDE, height=SIDE, format="rgb24").to_ndarray()
                      for i, f in enumerate(container.decode(stream)) if i in sample}
    return np.stack([chosen[i] for i in actual]), dict(decoded_frames=length,
        width=width, height=height, frame_indices=" ".join(map(str, actual)))


def prepare(dataset, ids_from=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    archive_path = DATA / f"{dataset}.zip"
    with ZipFile(archive_path) as archive:
        records = entries(archive, dataset)
    expected = 1000 if dataset == "hockey" else 2000
    assert len(records) == expected and sum(r["label"] for r in records) == expected // 2
    if ids_from is not None:
        if dataset != "rlvs":
            raise ValueError("Recorded partial-archive IDs apply only to RLVS")
        receipt = json.loads(ids_from.read_text(encoding="utf-8"))
        selected_ids = set(receipt["matched_ids"]) - set(receipt["excluded_ids_after_decode"])
        records = [record for record in records if record["number"] in selected_ids]
        expected = 2 * len(selected_ids)
        assert expected > 0 and len(records) == expected
    frames = np.zeros((expected, FRAMES, SIDE, SIDE, 3), dtype=np.uint8)
    local = threading.local()
    opened = []

    def one(item):
        i, record = item
        if not hasattr(local, "archive"):
            local.archive = ZipFile(archive_path)
            opened.append(local.archive)
        try:
            frames[i], info = decode(local.archive.read(record["entry"]))
            record.update(info, status="decoded")
        except (av.FFmpegError, ValueError, KeyError) as e:
            record.update(status="decode_failed", error=str(e))
        record["index"] = i

    try:
        with ThreadPoolExecutor(max_workers=5) as executor:
            for i, _ in enumerate(executor.map(one, enumerate(records)), 1):
                if i % 250 == 0:
                    print(dataset, i, "/", expected, flush=True)
    finally:
        for archive in opened:
            archive.close()
    np.save(DATA / f"{dataset}_rgb.npy", frames)
    metadata = pd.DataFrame(records).drop(columns="crc")
    metadata.to_csv(RESULTS / f"{dataset}_clips.csv", index=False)
    print(metadata.status.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["hockey", "rlvs"])
    p.add_argument("--ids-from", type=Path, help="Use recorded RLVS IDs to reproduce the pilot from a full ZIP")
    args = p.parse_args()
    prepare(args.dataset, args.ids_from)
