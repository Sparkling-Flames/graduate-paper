"""Verify regenerated development pixels against the archived scale-control run."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    args = ap.parse_args()
    pilot = args.repo / 'experiments/video_kd_pilot'
    current = pd.read_csv(args.data / 'decoded_development.csv').sort_values('index').reset_index(drop=True)
    previous = pd.read_csv(pilot / 'teacher_scale_control/data/decoded_development.csv').sort_values('index').reset_index(drop=True)
    pd.testing.assert_frame_equal(current, previous, check_dtype=False)
    assert len(current) == 924
    pixels = np.load(args.data / 'rlvs_development_rgb.npy', mmap_mode='r', allow_pickle=False)
    assert pixels.shape == (2000, 8, 64, 64, 3) and pixels.dtype == np.uint8
    for row in current.itertuples():
        assert hashlib.sha256(pixels[row.index].tobytes()).hexdigest() == row.pixel_sha256
    unused = np.setdiff1d(np.arange(2000), current['index'])
    assert len(unused) == 1076 and not np.any(pixels[unused])
    record = dict(pixel_hashes_matching_previous_cloud=924, all_receipt_columns_match=True,
                  heldout_or_external_decoded=False, other_zero_rows=len(unused))
    (args.data / 'input_reuse_audit.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
