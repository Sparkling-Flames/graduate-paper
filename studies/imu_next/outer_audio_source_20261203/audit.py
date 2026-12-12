"""Independently reconstruct the trial, verify archived provenance and refit fold 0, seed 1."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'outer_record_choice_20261203'
sys.path.insert(0, str(HERE.parent))
from fixed_train_audio_20261202.experiment import window_values
from run import audio_blocks, restrict
from classify import load_private
from extract import feature_function, stem
from review import review_table

MODES = ('native', 'common_g', 'rms')
CELLS = ('same_same', 'same_other', 'other_same', 'other_other')
AUDIO = slice(66, 118)


def raw_inputs(cache):
    inventory = review_table('window_inventory.csv')
    private, prior, _ = load_private(cache)
    keys = ['record', 'win']
    matching = private.set_index(keys).index.get_indexer(inventory.set_index(keys).index)
    assert np.all(matching >= 0)
    pd.testing.assert_frame_equal(private.iloc[matching][inventory.columns].reset_index(drop=True), inventory)
    context = prior['context_only'][matching]
    # This historical reader checks the full 52 statistics against the underlying MFCC frames.
    _, available = audio_blocks(cache, inventory, context)
    test, plans = restrict(inventory, available)
    keep = np.unique(np.concatenate([test, *(idx for idx, _ in plans)]))
    meta = inventory.iloc[keep].reset_index(drop=True).copy()
    context = context[keep]
    assert np.all(np.isfinite(context)) and context.shape == (2769, 53)

    samples = pd.read_csv(cache / 'attoumi_sample.csv')
    extract = feature_function(cache)
    features = {mode: np.empty((len(meta), 119)) for mode in MODES}
    for matrix in features.values():
        matrix[:, 66:] = context
    for record, group in meta.groupby('record'):
        source = samples.iloc[record]
        signal = np.loadtxt(cache / 'attoumi_raw' / (stem(source.person, source.timestamp) + '_acc.dat'))
        assert set(group.win) == {0, 1, 2} and len(group) == 3
        for pos, slot in group.win.items():
            values = window_values(signal, slot)
            frame = pd.DataFrame(values, columns=['X', 'Y', 'Z'])
            native = extract(frame, 0, 80).iloc[0].to_numpy()
            features['native'][pos, :66] = native
            features['common_g'][pos, :66] = (extract(frame / 9.80665, 0, 80).iloc[0].to_numpy()
                                               if source.platform == 'android' else native)
            scaled = values / np.sqrt(np.mean(values ** 2))
            features['rms'][pos, :66] = extract(pd.DataFrame(scaled, columns=frame.columns), 0, 80).iloc[0]
    assert all(np.isfinite(matrix).all() for matrix in features.values())
    return meta, features


def trial_rows(meta, features):
    rng = np.random.default_rng(1203)
    fold_of, slot_of = {}, {}
    for _, rows in meta.groupby(['person', 'label'], sort=True):
        recs = np.unique(rows.record)
        if len(recs) == 3:
            recs = rng.permutation(recs)
            fold_of.update({r: f for f, r in enumerate(recs)})
            slot_of.update(dict.fromkeys(recs, int(rng.integers(3))))
        else:
            assert len(recs) < 3
    folds = meta.record.map(fold_of).fillna(-1).astype(int)
    triples = folds >= 0
    records = list(meta.loc[triples, 'record'].unique()) + list(meta.loc[~triples, 'record'].unique())
    people = sorted(meta.loc[triples, 'person'].unique()) + sorted(set(meta.person) - set(meta.loc[triples, 'person']))
    rows = pd.DataFrame(dict(record=meta.record.map(dict(zip(records, range(len(records))))),
                             person=meta.person.map(dict(zip(people, range(len(people))))),
                             class_id=pd.factorize(meta.label, sort=True)[0], window=meta.win, outer_fold=folds,
                             slot=meta.record.map(slot_of).fillna(-1).astype(int)))
    prior_index = pd.read_csv(PRIOR / 'test_index.csv')
    pd.testing.assert_frame_equal(rows.loc[triples, prior_index.columns].reset_index(drop=True), prior_index,
                                  check_dtype=False, check_exact=True)
    assert len(prior_index) == 2493 and (~triples).sum() == 276
    audio = features['native'][:, AUDIO]
    for name, array in [('content', audio), ('content32', audio.astype(np.float32))]:
        _, identity = np.unique(array, axis=0, return_inverse=True)
        rows[name] = pd.factorize(identity)[0]
    per_record = rows.drop_duplicates('record')
    assert rows.groupby('record')[['content', 'content32']].nunique().eq(1).all().all()
    summary = dict(eligible_recordings=len(per_record), raw_audio_summaries_checked=len(per_record),
                   distinct_record_audio_vectors=int(per_record.content.nunique()),
                   distinct_record_audio_vectors_float32=int(per_record.content32.nunique()),
                   outer_index_rows_checked=len(prior_index), background_windows=int((~triples).sum()))
    return rows, summary


def reconstruct(rows, features):
    folds = rows.outer_fold.to_numpy()
    anchor = rows.window.eq(rows.slot).to_numpy()
    background = folds < 0
    expected_predictions = np.full((4, 3, 1108), -1, np.int8)
    indices, provenance, exposure = [], [], []
    changed_columns = []
    for fold in range(3):
        inner = np.flatnonzero((folds != fold) & ~background & ~anchor)
        targets = rows.iloc[inner]
        assert len(inner) == 1108
        counterpart = rows.loc[(folds != fold) & anchor].set_index(['person', 'class_id', 'outer_fold'])

        def paired(subset):
            # Each inner person/class occurs once on each of the other two outer indices.
            other_fold = 3 - fold - subset.outer_fold
            lookup = pd.MultiIndex.from_arrays([subset.person, subset.class_id, other_fold])
            return counterpart.loc[lookup].record.to_numpy()

        indices.append(pd.DataFrame(dict(fold=fold, position=np.arange(len(inner)),
                                         person=targets.person.to_numpy(), record=targets.record.to_numpy(),
                                         window=targets.window.to_numpy(), class_id=targets.class_id.to_numpy(),
                                         pair_record=paired(targets), anchor_window=targets.slot.to_numpy(),
                                         audio_content=targets.content.to_numpy())))
        for direction, offset in [('left', 1), ('right', 2)]:
            train = np.flatnonzero(background | (anchor & (folds == (fold + offset) % 3)))
            material = rows.iloc[train]
            anchor_positions = np.flatnonzero(anchor[train])
            own = material.iloc[anchor_positions]
            rec_to_anchor = rows.loc[anchor].reset_index().set_index('record')['index']
            paired_rows = rec_to_anchor.loc[paired(own)].to_numpy()
            assert len(train) == 553 and len(own) == 277 and len(set(paired_rows)) == 277
            assert not set(train).intersection(inner)
            np.testing.assert_array_equal(own[['person', 'class_id', 'window']],
                                          rows.iloc[paired_rows][['person', 'class_id', 'window']])
            assert np.all(own.record.to_numpy() != rows.iloc[paired_rows].record.to_numpy())
            assert not np.any(folds[np.r_[train, inner, paired_rows]] == fold)
            is_same = targets.record.isin(own.record).to_numpy()
            for swap in (False, True):
                donor = train.copy()
                if swap:
                    donor[anchor_positions] = paired_rows
                source = rows.iloc[donor]
                audio = features['native'][:, AUDIO]
                changes = np.count_nonzero(audio[train] != audio[donor], axis=1)
                if swap:
                    changed_columns.extend(changes[anchor_positions].tolist())
                provenance.append(pd.DataFrame(dict(fold=fold, side=direction, source='paired' if swap else 'own',
                    train_position=np.arange(len(train)), role=np.where(anchor[train], 'anchor', 'background'),
                    person=material.person.to_numpy(), record=material.record.to_numpy(),
                    window=material.window.to_numpy(), class_id=material.class_id.to_numpy(),
                    audio_donor_record=source.record.to_numpy(), audio_donor_window=source.window.to_numpy(),
                    original_audio_content=material.content.to_numpy(), train_audio_content=source.content.to_numpy(),
                    audio_changed_columns=changes)))
                for same in (True, False):
                    mask = is_same == same
                    cell = CELLS.index(('same' if same else 'other') + '_' + ('same' if same != swap else 'other'))
                    target = targets.loc[mask]
                    np.testing.assert_array_equal(target.record.isin(source.record), same != swap)
                    exposure.append((fold, CELLS[cell], len(target), target.content.isin(source.content).sum(),
                                     target.content32.isin(source.content32).sum()))
                for m, mode in enumerate(MODES):
                    matrix = features[mode]
                    # Assemble inputs by column blocks independently of the production in-place replacement.
                    x = np.column_stack((matrix[train, :66], audio[donor], matrix[train, -1]))
                    np.testing.assert_array_equal(x[~anchor[train]], matrix[train[~anchor[train]]])
                    np.testing.assert_array_equal(x[:, :66], matrix[train, :66])
                    np.testing.assert_array_equal(x[:, -1], matrix[train, -1])
                    if fold == 0:
                        model = ExtraTreesClassifier(n_estimators=8, criterion='entropy', max_features='sqrt',
                                                     class_weight='balanced', random_state=1)
                        predicted = model.fit(x, material.class_id.to_numpy()).predict(matrix[inner])
                        for is_own_target, cell in [(True, 1 if swap else 0), (False, 2 if swap else 3)]:
                            mask = is_same == is_own_target
                            expected_predictions[cell, m, mask] = predicted[mask]
    assert np.all(expected_predictions >= 0)
    exposures = pd.DataFrame(exposure, columns=['fold', 'cell', 'target_windows', 'matches_52', 'matches_52_float32'])
    exposures = exposures.groupby(['fold', 'cell'], as_index=False).sum()
    assert (exposures.target_windows == 1108).all()
    ncol, freq = np.unique(changed_columns, return_counts=True)
    stats = dict(exposure_by_fold_and_cell=exposures.to_dict('records'),
                 changed_audio_columns_per_swapped_anchor={str(k): int(v) for k, v in zip(ncol, freq)},
                 reconstructed_training_arrangements=12, rows_per_arrangement=553,
                 paired_anchor_rows_per_arrangement=277, fixed_non_audio_columns=67,
                 changed_background_rows=0, outer_rows_used_in_inner_fits_or_scoring=0)
    return pd.concat(indices, ignore_index=True), pd.concat(provenance, ignore_index=True), expected_predictions, stats


def audit_outer_routing(pred, truth):
    outer_fold = pd.read_csv(PRIOR / 'test_index.csv').outer_fold.to_numpy()
    with np.load(PRIOR / 'outer_predictions.npz') as d:
        candidates = d['predictions'][:3]
    choices, outer = [], []
    for c in range(len(CELLS)):
        chosen = []
        routed = np.empty_like(candidates[0])
        for f in range(3):
            means = [np.mean([f1_score(truth[f], p, labels=np.arange(15), average='macro', zero_division=0)
                              for p in seed_preds]) for seed_preds in pred[f, c]]
            chosen.append(int(np.argmax(means)))
            mask = outer_fold == f
            routed[:, mask] = candidates[chosen[-1]][:, mask]
        choices.append([MODES[m] for m in chosen])
        outer.append(routed)
    stored = pd.read_csv(HERE / 'choices.csv').pivot(index='cell', columns='fold', values='choice')
    np.testing.assert_array_equal(choices, stored.loc[list(CELLS)])
    comparisons = []
    for a, b in [(1, 0), (3, 2), (2, 0), (3, 1)]:
        comparisons.append(dict(policy=CELLS[a], reference=CELLS[b],
                                changed_folds=[f for f in range(3) if choices[a][f] != choices[b][f]],
                                inner_different_predictions=int(np.sum(pred[:, a] != pred[:, b])),
                                inner_prediction_comparisons=int(pred[:, a].size),
                                outer_different_predictions=int(np.sum(outer[a] != outer[b])),
                                outer_prediction_comparisons=int(outer[a].size)))
    return dict(reselected_candidates_by_fold=dict(zip(CELLS, choices)), routing_comparisons=comparisons)


def verify(cache):
    meta, features = raw_inputs(cache)
    rows, summary = trial_rows(meta, features)
    index, provenance, refit, stats = reconstruct(rows, features)
    for expected, filename in [(index, 'inner_index.csv'), (provenance, 'provenance.csv')]:
        pd.testing.assert_frame_equal(expected, pd.read_csv(HERE / filename), check_dtype=False, check_exact=True)
    with np.load(HERE / 'inner_predictions.npz') as d:
        np.testing.assert_array_equal(d['cells'], CELLS)
        np.testing.assert_array_equal(d['modes'], MODES)
        np.testing.assert_array_equal(d['seeds'], np.arange(1, 21))
        np.testing.assert_array_equal(d['truth'], index.class_id.to_numpy().reshape(3, 1108))
        pred = d['predictions']
        np.testing.assert_array_equal(pred[0, :, :, 0, :], refit)
        summary.update(audit_outer_routing(pred, d['truth']))
    summary.update(stats, provenance_rows_checked=len(provenance), inner_index_rows_checked=len(index),
                   refitted_fold=0, refitted_seed=1, refitted_models=12, refitted_candidates=list(MODES),
                   refitted_cells=list(CELLS), refitted_prediction_entries=int(refit.size), disagreements=0)
    (HERE / 'audit.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    print(f'Matched {len(provenance)} provenance rows and {refit.size} held-out predictions.')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        verify(Path(sys.argv[1]))
