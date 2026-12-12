"""Replay the archived audit using fixed local Git inputs and compare both JSON outputs."""
from pathlib import Path, PurePosixPath
import json
import math
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import sklearn
import scipy


def compare(reference, actual):
    if isinstance(reference, dict):
        assert reference.keys() == actual.keys(), "different result fields"
        return max((compare(v, actual[k]) for k, v in reference.items()), default=0.0)
    if isinstance(reference, list):
        assert isinstance(actual, list) and len(reference) == len(actual), "different result rows"
        return max((compare(a, b) for a, b in zip(reference, actual)), default=0.0)
    if isinstance(reference, float):
        error = abs(reference - actual)
        assert math.isfinite(error) and error <= 1e-9, (reference, actual)
        return error
    assert reference == actual, (reference, actual)
    return 0.0


def reproduce(package, repo):
    manifest = json.loads((package / "input_manifest.json").read_text(encoding="utf-8"))
    revision = manifest["commit"]
    prefix = f"/{manifest['repository']}/{revision}/"
    scripts = ["audit_saved_results.py", "extra128/analyze_extra128.py"]
    outputs = [
        "saved_prediction_audit.json",
        "extra128/extra128_metric_and_mixture_diagnostic.json",
    ]
    with tempfile.TemporaryDirectory(prefix="journal-review-") as folder:
        work = Path(folder)
        for item in manifest["inputs"]:
            url = urlsplit(item["url"])
            assert url.netloc == "raw.githubusercontent.com" and url.path.startswith(prefix)
            source = url.path[len(prefix) :]
            name = PurePosixPath(item["local_path"])
            assert not name.is_absolute() and ".." not in name.parts
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(
                subprocess.check_output(["git", "show", f"{revision}:{source}"], cwd=repo)
            )
        for script in scripts:
            dest = work / script
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(package / script, dest)
            run = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(dest)],
                cwd=work,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            if run.returncode:
                raise RuntimeError(run.stderr)
        return {
            "revision": revision,
            "inputs_from_fixed_git_commit": len(manifest["inputs"]),
            "versions": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "sklearn": sklearn.__version__,
                "scipy": scipy.__version__,
            },
            "max_absolute_numeric_difference": {
                name: compare(
                    json.loads((package / name).read_text(encoding="utf-8")),
                    json.loads((work / name).read_text(encoding="utf-8")),
                )
                for name in outputs
            },
        }


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    print(json.dumps(reproduce(here / "original_package", here.parents[2]), indent=2))
