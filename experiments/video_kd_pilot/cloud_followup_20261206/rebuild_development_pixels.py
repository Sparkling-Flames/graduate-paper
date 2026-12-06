"""Rebuild only the 924 development clips from the original public RLVS archive.

Unselected indices remain zero in the original 2000-row cache layout. No
holdout/external video is decoded or used. Run training only through a loader
that enforces fold >= 0. ZIP member CRC and original frame positions are checked.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED
import zlib

import av
import numpy as np
import pandas as pd


def main(repo, output, workers=5):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo / 'experiments/video_kd_pilot'))
    from fetch_rlvs import URL, read_range
    from prepare import decode

    manifest = pd.read_csv(repo / 'experiments/video_kd_pilot/grouped_v2/manifest.csv')
    all_rows = manifest.query("dataset == 'rlvs_full'")
    rows = all_rows.query('fold >= 0').copy()
    assert len(rows) == 924 and rows['index'].is_unique
    receipt_path = output / 'decoded_development.csv'
    completed = pd.read_csv(receipt_path).to_dict('records') if receipt_path.exists() else []
    done = {r['index'] for r in completed}
    assert done.issubset(set(rows['index']))
    cache = output / 'rlvs_development_rgb.npy'
    if cache.exists():
        frames = np.lib.format.open_memmap(cache, mode='r+')
    else:
        assert not done
        frames = np.lib.format.open_memmap(cache, mode='w+', dtype=np.uint8,
                                          shape=(int(all_rows['index'].max()) + 1, 8, 64, 64, 3))
        frames[:] = 0
    assert frames.shape == (2000, 8, 64, 64, 3)

    directory_path = output / 'central_directory.bin'
    if directory_path.exists():
        directory_tail = directory_path.read_bytes()
        # A temporary redirected URL may be reused locally, never published.
        signed = output / 'upstream_url.txt'
        download_url = signed.read_text() if signed.exists() else URL
    else:
        tail, _, download_url = read_range(URL, '-65536')
        loc = tail.rindex(b'PK\x05\x06')
        eocd = struct.unpack_from('<4s4H2IH', tail, loc)
        cd_length, cd_start = eocd[5:7]
        directory, _, _ = read_range(download_url, f'{cd_start}-{cd_start+cd_length-1}')
        directory_tail = directory + tail[loc:]
        directory_path.write_bytes(directory_tail)
    loc = directory_tail.rindex(b'PK\x05\x06')
    cd_start = struct.unpack_from('<4s4H2IH', directory_tail, loc)[6]
    listing = ZipFile(io.BytesIO(directory_tail))
    infos = sorted(listing.infolist(), key=lambda r: r.header_offset)
    ends = {r.filename: (infos[i+1].header_offset+cd_start if i+1 < len(infos) else cd_start)
            for i,r in enumerate(infos)}
    entries = []
    for row in rows.itertuples():
        if row.index in done:
            continue
        info = listing.getinfo(row.entry)
        assert info.file_size == row.bytes and info.compress_type == ZIP_DEFLATED
        entries.append(dict(row=row, info=info, first=info.header_offset+cd_start,
                            last=ends[info.filename]-1))
    entries.sort(key=lambda x: x['first'])
    # Combine adjacent members to reduce HTTP overhead. Bytes in gaps are never decoded.
    blocks = []
    for entry in entries:
        if blocks and entry['first']-blocks[-1]['last'] <= 65536 and entry['last']-blocks[-1]['first'] < 8*1024**2:
            blocks[-1]['last'] = entry['last']
            blocks[-1]['entries'].append(entry)
        else:
            blocks.append(dict(first=entry['first'], last=entry['last'], entries=[entry]))
    print('development clips remaining', len(entries), 'range requests', len(blocks),
          'compressed GB', sum(b['last']-b['first']+1 for b in blocks)/1e9, flush=True)
    started = time.monotonic()

    def process(block):
        payload, _, _ = read_range(download_url, f"{block['first']}-{block['last']}")
        records = []
        for e in block['entries']:
            row, info = e['row'], e['info']
            local = e['first']-block['first']
            assert payload[local:local+4] == b'PK\x03\x04'
            name_length, extra_length = struct.unpack_from('<HH', payload, local+26)
            assert payload[local+30:local+30+name_length].decode() == row.entry
            offset = local+30+name_length+extra_length
            blob = zlib.decompress(payload[offset:offset+info.compress_size], -15)
            assert len(blob) == info.file_size and zlib.crc32(blob) == info.CRC
            image, metadata = decode(blob)
            assert metadata['decoded_frames'] == row.decoded_frames
            assert metadata['frame_indices'] == row.frame_indices
            assert metadata['width'] == row.width and metadata['height'] == row.height
            frames[row.index] = image
            records.append(dict(index=row.index, clip=row.clip, fold=row.fold, group=row.group,
                                label=row.label, source_crc32=info.CRC,
                                pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(), **metadata))
        return records

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, b) for b in blocks]
        for i,f in enumerate(as_completed(futures),1):
            completed.extend(f.result())
            frames.flush()
            pd.DataFrame(completed).sort_values('index').to_csv(receipt_path,index=False)
            if i % 10 == 0 or i == len(blocks):
                print('decoded',len(completed),'/ 924','seconds',round(time.monotonic()-started,1),flush=True)
    assert len(completed) == 924
    assert set(pd.DataFrame(completed)['index']) == set(rows['index'])
    assert not np.any(frames[all_rows.query('fold < 0')['index'].to_numpy()])
    (output / 'pixel_scope.json').write_text(json.dumps(dict(
        source=URL, scope='924 development clips only; original indices, other cache rows are zero',
        decoded_clips=924, groups=80, holdout_decoded=False, external_decoded=False,
        archive_member_crc_verified=True, archived_frame_positions_verified=True,
        decoder=f'PyAV {av.__version__}', ffmpeg={k:list(v) for k,v in av.library_versions.items()},
        pixel_equivalence='Same source bytes and sampling/resize recipe; old pixel-cache hashes unavailable. '
                          'Backend-specific numerical differences must be measured with archived models.',
        elapsed_seconds=time.monotonic()-started,
    ),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args();main(a.repo,a.output,a.workers)
