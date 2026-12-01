"""Analytical counterexample: a closed trajectory need not resist label reversal.

This produces simulated paths, not observations of human participants. Endpoint
distance/path length cannot distinguish a reversible circular traversal from an
out-and-back trajectory invariant under time reversal.
"""
from pathlib import Path
import csv
import numpy as np


def path_metrics(name, points):
    steps = np.diff(points, axis=0)
    length = float(np.linalg.norm(steps, axis=1).sum())
    displacement = float(np.linalg.norm(points[-1] - points[0]))
    # Closing segment contributes zero here because both examples are closed.
    def signed_area(xy):
        return .5 * float(np.sum(xy[:-1, 0] * xy[1:, 1]
                                - xy[1:, 0] * xy[:-1, 1]))
    area = signed_area(points[:, :2])
    rev = points[::-1]
    return dict(
        path=name,
        endpoint_distance_over_path=displacement / length,
        signed_area_xy=area,
        signed_area_xy_reversed=signed_area(rev[:, :2]),
        forward_reverse_pointwise_rms=float(np.sqrt(np.mean((points - rev)**2))),
    )


if __name__ == "__main__":
    t = np.linspace(0., 1., 1001)
    circle = np.column_stack([np.cos(2*np.pi*t), np.sin(2*np.pi*t), np.zeros_like(t)])
    out_and_back = np.column_stack([(1-np.cos(2*np.pi*t))/2,
                                   np.zeros_like(t), np.zeros_like(t)])
    rows = [path_metrics("one_circle", circle),
            path_metrics("symmetric_out_and_back", out_and_back)]
    out = Path(__file__).with_name("closed_path_counterexample.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)
