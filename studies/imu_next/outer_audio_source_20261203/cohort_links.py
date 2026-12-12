"""Link the two previously anonymized test indices by their common source windows."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fixed_train_audio_20261202.experiment import inputs


def run(cache):
    meta, _, _, _, tested, plans = inputs(cache)
    key = ["record", "win"]
    assert not meta.duplicated(key).any()
    old_test = meta.iloc[tested].copy()
    old_index = pd.read_csv(HERE.parent / "fixed_audio_learners_20261203/test_index.csv")
    old_codes = pd.factorize(old_test.record)[0]
    np.testing.assert_array_equal(old_codes, old_index.record)
    np.testing.assert_array_equal(old_test.win, old_index.slot)
    np.testing.assert_array_equal(old_test.label, old_index.label)
    np.testing.assert_array_equal(old_test.platform, old_index.platform)
    np.testing.assert_array_equal(pd.factorize(old_test.person, sort=True)[0], old_index.person)
    assert old_index.window.tolist() == list(range(len(old_test)))

    used = np.unique(np.concatenate([tested, *[train for train, _ in plans]]))
    rows = meta.iloc[used]
    eligible = rows.groupby(["person", "label"]).record.transform("nunique").eq(3)
    outer = rows.loc[eligible].copy()
    saved = pd.read_csv(HERE.parent / "outer_record_choice_20261203/test_index.csv")
    np.testing.assert_array_equal(pd.factorize(outer.record)[0], saved.record)
    np.testing.assert_array_equal(pd.factorize(outer.person, sort=True)[0], saved.person)
    np.testing.assert_array_equal(pd.factorize(outer.label, sort=True)[0], saved.class_id)
    np.testing.assert_array_equal(outer.win, saved.window)

    outer["outer_position"] = np.arange(len(outer))
    old_test["fixed_audio_test_position"] = old_index.window.to_numpy()
    joined = outer.merge(old_test[key + ["fixed_audio_test_position"]], on=key, how="left",
                         sort=False, validate="one_to_one")
    joined = joined.sort_values("outer_position")
    paired = joined.record.isin(old_test.record)
    matched = joined.fixed_audio_test_position.notna()
    joined["fixed_audio_role"] = np.select([matched, paired], ["test", "paired_anchor"],
                                          default="common_background")
    # Both complementary training fits use every background row.
    common_train = np.intersect1d(plans[0][0], plans[1][0])
    assert set(outer.index[~outer.record.isin(old_test.record)]).issubset(set(common_train))
    assert (len(joined), matched.sum(), joined.loc[matched, "record"].nunique()) == (2493, 1108, 554)
    assert joined.loc[~paired, "record"].nunique() == 277
    assert joined.loc[matched, "person"].nunique() == 50
    joined["fixed_audio_test_position"] = joined.fixed_audio_test_position.astype("Int64")
    # The row references link the public indices, without publishing the source recording keys.
    joined[["outer_position", "fixed_audio_role", "fixed_audio_test_position"]].to_csv(
        HERE / "cohort_links.csv", index=False)
    print(joined.fixed_audio_role.value_counts().to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
