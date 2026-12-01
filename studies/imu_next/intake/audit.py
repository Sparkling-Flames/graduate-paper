"""Verify the released five-phone averages against the bundled source files."""
import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

G0 = 9.80665
OUTPUT = Path(__file__).resolve().parent
REV = "dd3dac5af61c1109c23efdebf82ec2b210ad05ec"
SIX = [f"{name}_{axis}" for name in ("Lin", "Gyro") for axis in "xyz"]


def read_sensor(raw, prefix):
    positions = []
    for suffix in ("", ".1", ".2", ".3", ".4"):
        cols = [prefix + axis + suffix for axis in "xyz"]
        positions.append(raw[cols].to_numpy(dtype=float))
    return np.stack(positions, axis=1)


def md_gravity_error(acc, linear, scale):
    gravity = np.linalg.norm(acc - linear * scale, axis=2)
    return float(np.median(abs(gravity - G0)))


def audit(z, root, path, person, source_code):
    with z.open(root + f"Raw Datasets/DataSet/Participant_{person}.csv") as stream:
        raw = pd.read_csv(stream, header=1)
    with z.open(path) as stream:
        out = pd.read_csv(stream)
    assert len(raw) == len(out) and np.array_equal(out.ID, np.arange(len(raw)))
    labels = raw.iloc[:, -1].astype(str).str.strip().str.lower()
    # Participant 8 spells upstairs as upsatirs in the upstream raw CSV.
    normalized = labels.replace({"upsatirs": "upstairs"})
    assert np.array_equal(normalized, out.label_of_activity.astype(str).str.strip().str.lower())
    static = labels.isin(["sitting", "standing"]).to_numpy()
    assert static.any() and (~static).any()

    acc, lin, gyro = [read_sensor(raw, name) for name in ("A", "L", "G")]
    assert all(np.isfinite(x).all() for x in (acc, lin, gyro))
    avg_lin, avg_gyro = lin.mean(axis=1), gyro.mean(axis=1)
    export = out[SIX].to_numpy()
    diff = np.abs(np.column_stack([avg_lin, avg_gyro]) - export)
    gravity_si = md_gravity_error(acc[~static], lin[~static], 1)
    gravity_g = md_gravity_error(acc[~static], lin[~static], G0)
    stationary = float(np.median(np.linalg.norm(acc[static], axis=2)))
    phys_si = abs(stationary - G0) < abs(stationary - 1) and gravity_si < gravity_g
    matches = bool(np.max(diff) < 1e-9)
    assert set(SIX).issubset(out.columns)
    # Test the published code for all six per-participant transformations.
    formulas = []
    for col in SIX:
        signal, axis = col.split("_")
        letter = "L" if signal == "Lin" else "G"
        inputs = ",".join(f"'{letter}{axis}_{body}'" for body in ("LP", "RP", "Wr", "UA", "Blt"))
        formulas.append(f"p{person}['{col}']=p{person}[[{inputs}]].mean(axis=1)")
    has_transform = all(f in source_code for f in formulas)
    return {
        "file": Path(path).name, "participant": person, "rows": len(raw),
        "header_explicit_units": any(re.search(r"m/s|m_s2|mps2|rad/s|_g$", c, re.I) for c in out.columns), "all_six_mean_formulas_in_notebook": has_transform,
        "source_decision": "SI" if has_transform else "review",
        "adjudicated_unit": "SI" if matches and phys_si else "unresolved",
        "max_abs_diff_six_axes": float(diff.max()),
        "max_abs_diff_linear": float(diff[:, :3].max()),
        "mean_abs_diff_linear_if_raw_divided_by_g": float(np.abs(export[:, :3] - avg_lin / G0).mean()),
        "mean_abs_diff_linear_if_raw_multiplied_by_g": float(np.abs(export[:, :3] - avg_lin * G0).mean()),
        "static_total_norm_median": stationary,
        "moving_raw_gravity_error_if_SI": gravity_si, "moving_raw_gravity_error_if_g": gravity_g,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    args = parser.parse_args()
    with ZipFile(args.zip_path) as z:
        root = z.namelist()[0].split("/")[0] + "/"
        assert REV in root
        package_readme = z.read(root + "README.md").decode().lower()
        raw_readme = z.read(root + "Raw Datasets/DataSet/Readme.txt").decode("cp1252").lower()
        assert "utwente.nl" in package_readme and "linear acceleration sensor" in raw_readme
        nb = json.loads(z.read(root + "raw_to_window_making.ipynb"))
        code = re.sub(r"\s+", "", "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"))
        files = []
        for path in z.namelist():
            m = re.fullmatch(re.escape(root) + r"Created Datasets/Mean_Signal_of_5_positions/p(\d+)\.csv", path)
            if m:
                files.append((int(m[1]), path))
        assert files
        rows = [audit(z, root, path, person, code) for person, path in sorted(files)]
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / "file_audit.csv", index=False)
    print(results[["file","rows","source_decision","adjudicated_unit","max_abs_diff_six_axes",
                   "static_total_norm_median","moving_raw_gravity_error_if_SI","moving_raw_gravity_error_if_g"]].to_string(index=False))


if __name__ == "__main__":
    main()
