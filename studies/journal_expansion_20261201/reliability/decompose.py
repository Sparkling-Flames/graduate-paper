"""Post-hoc 2x2 decomposition of unit choices and review ranking; no fitting."""
from pathlib import Path
import sys
import pandas as pd
from run import HERE, FEATURES, counts


def main(folder: Path):
    p = pd.read_csv(folder / "paired_predictions_and_ranks.csv.gz", dtype={"person": "string", "device": "string"})
    rows = []
    for domain, d in p.groupby("domain"):
        a = d[d.method.eq("paired_ratio")].set_index(["record", "encoding"])
        for method in FEATURES:
            model = d[d.method.eq(method)].set_index(["record", "encoding"]).loc[a.index]
            for chooser, ch in (("paired_ratio", a), (method, model)):
                for ranker, rk in (("paired_ratio", a), (method, model)):
                    q = ch.reset_index().copy()
                    select = rk.selected_primary.to_numpy()
                    rows.append({"domain": domain, "compared_model": method,
                                 "chooser": chooser, "ranker": ranker, **counts(q, select)})
    out = pd.DataFrame(rows)
    out.to_csv(folder / "choice_ranking_decomposition.csv", index=False)
    print(out[["domain", "compared_model", "chooser", "ranker", "automatic", "si_wrong", "g_wrong"]].to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results")
