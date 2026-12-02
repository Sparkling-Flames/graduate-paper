"""Audit downloaded official XD-Violence manifests without loading feature arrays.

Usage: python audit_xd_manifest.py --directory PATH

Expected local files: xd_list_audio.list, xd_list_audio_test.list,
xd_list_rgb.list, xd_list_rgb_test.list.
Original URLs: https://github.com/Roc-Ng/XDVioDet/tree/master/list
The snapshot commit and file digests are recorded in xd_snapshot.json.
This is a manifest audit, not a claim that footage or features were verified.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default=str(pathlib.Path(__file__).parent))
    root = pathlib.Path(parser.parse_args().directory)

    def reads(name):
        return [pathlib.PurePosixPath(row).name for row in
                (root / name).read_text().splitlines() if row.strip()]

    def aid(name):
        return name.removesuffix("__vggish.npy")

    def rid(name):
        return re.sub(r"__[0-4]\.npy$", "", name)

    def source(name):
        return name.split("__#")[0]

    def seconds(text):
        hours, minutes, secs = map(int, text.split("-"))
        return hours * 3600 + minutes * 60 + secs

    def intervals(names):
        rows = []
        pattern = r"(.+?)__#(\d{2}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})_label_(.+)"
        for name in names:
            match = re.fullmatch(pattern, name)
            if match:
                rows.append({"id": name, "source": match[1],
                             "start": seconds(match[2]), "end": seconds(match[3])})
        return rows

    train = list(map(aid, reads("xd_list_audio.list")))
    test = list(map(aid, reads("xd_list_audio_test.list")))
    rgb_train = list(map(rid, reads("xd_list_rgb.list")))
    rgb_test = list(map(rid, reads("xd_list_rgb_test.list")))
    report = {}
    for split, audio, rgb in [("train", train, rgb_train), ("test", test, rgb_test)]:
        sources = collections.Counter(map(source, audio))
        mismatches = sum(i // 5 >= len(audio) or value != audio[i // 5]
                         for i, value in enumerate(rgb))
        report[split] = {
            "audio_entries": len(audio), "audio_unique": len(set(audio)),
            "rgb_entries": len(rgb), "rgb_unique_clip_ids": len(set(rgb)),
            "rgb_crops_per_clip": dict(collections.Counter(collections.Counter(rgb).values())),
            "index_div_5_mismatches": mismatches,
            "source_prefixes": len(sources),
            "named_non_youtube_prefixes": sum(not name.startswith("v=") for name in sources),
            "youtube_id_prefixes": sum(name.startswith("v=") for name in sources),
        }
    train_sources, test_sources = set(map(source, train)), set(map(source, test))
    common = train_sources & test_sources
    report["cross_split"] = {
        "identical_clip_ids": len(set(train) & set(test)),
        "shared_source_prefixes": len(common),
        "shared_non_youtube_named_prefixes": sum(not name.startswith("v=") for name in common),
        "shared_youtube_id_prefixes": sum(name.startswith("v=") for name in common),
        "test_clips_with_source_prefix_in_train": sum(source(name) in train_sources for name in test),
        "shared_source_examples": sorted(common)[:20],
    }
    report["scope"] = ("Manifest and code audit only. No videos or feature arrays read. "
                       "Shared source prefixes do not prove duplicate clips or an invalid split. "
                       "A non-v= prefix is a name, not a verified movie identity.")
    (root / "xd_manifest_audit.json").write_text(json.dumps(report, indent=2))

    train_times, test_times = intervals(train), intervals(test)
    grouped = collections.defaultdict(list)
    for row in train_times:
        grouped[row["source"]].append(row)
    overlaps = []
    for test_row in test_times:
        for train_row in grouped[test_row["source"]]:
            overlap = min(test_row["end"], train_row["end"]) - max(test_row["start"], train_row["start"])
            if overlap > 0:
                overlaps.append({"train": train_row["id"], "test": test_row["id"],
                                 "overlap_seconds": overlap,
                                 "test_duration": test_row["end"] - test_row["start"]})
    timing = {
        "parsed_train": len(train_times), "parsed_test": len(test_times),
        "positive_cross_split_time_overlap_pairs": len(overlaps),
        "test_clips_with_positive_overlap": len({row["test"] for row in overlaps}),
        "overlaps": overlaps,
        "scope": ("Filename timestamp audit only: assumes shared source names and HH-MM-SS "
                  "ranges denote the same timeline. Not verified against actual footage."),
    }
    (root / "xd_manifest_time_overlap.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps({"manifest": report, "timing": timing}, indent=2))


if __name__ == "__main__":
    main()
