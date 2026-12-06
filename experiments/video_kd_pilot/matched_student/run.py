"""RLVS development-only paired comparison of rich- and matched-input teacher targets."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "temperature_review"))
from temperature import CONFIG, GRID, OUT, SEEDS, fit, get_data, network, predict, refresh_bn, f1_nll
from teacher import DATA, features


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    assert CONFIG["kd_temperature"] == 2 and CONFIG["kd_lambda_teacher_weight"] == 0.5
    dev = pd.read_csv(OUT / "manifest.csv").query("dataset=='rlvs_full' and fold>=0")
    pixels = np.load(DATA / "rlvs_full_rgb.npy", mmap_mode="r")
    vectors = features(dev, pixels=pixels)
    torch.backends.cudnn.deterministic = True
    previous = HERE.parent / "temperature_review"
    archive = pd.read_csv(previous / "input_predictions.csv.gz").query("model=='R3D_8x64'")
    rich = pd.read_csv(previous / "development_predictions.csv.gz").query("T==2").rename(
        columns={"p": "rich_p", "teacher": "rich_teacher_margin", "epoch": "rich_epoch"})
    predictions, hints = [], []
    for fold in range(4):
        train = dev.fold.ne(fold)
        val = dev.loc[~train]
        rows, args = get_data("rlvs_full", fold)
        x, y, v, vy = args
        assert np.array_equal(rows["clip"], dev.loc[train, "clip"])
        assert np.array_equal(vy.cpu(), val.label)
        head = LogisticRegression(C=1, max_iter=2000).fit(
            vectors[train].reshape(-1, 512), np.repeat(dev.loc[train, "label"], 2))
        assert head.n_iter_.max() < head.max_iter
        margins = head.decision_function(vectors.reshape(-1, 512)).reshape(-1, 2)
        matched_teacher = expit(margins[~train, 0])
        prior = archive.set_index("clip").loc[val["clip"], "p"]
        print("matched teacher reconstruction", fold, "max probability difference",
              float(np.max(np.abs(matched_teacher - prior))), flush=True)
        np.testing.assert_array_equal(matched_teacher > .5, prior > .5)
        np.testing.assert_allclose(matched_teacher, prior, atol=1e-7, rtol=0)
        hints.append(dev[["clip","fold"]].rename(columns={"fold":"clip_fold"}).assign(
            fold=fold, raw=margins[:,0], flip=margins[:,1]))
        margin = torch.tensor(margins[train], device="cuda", dtype=torch.float32)
        targets = torch.stack([-margin / 2, margin / 2], dim=-1)
        for seed in SEEDS:
            path = HERE / "fits" / str(fold) / str(seed)
            fit(path, "kd", seed, *args, targets, epochs=60, save_epochs=GRID)
            curve, probs = [], {}
            for epoch in GRID:
                logits = predict(refresh_bn(network(path, f"epoch_{epoch}.pt"), x), v)
                f1, nll = f1_nll(logits, vy)
                curve.append(dict(epoch=epoch, f1=f1, nll=nll))
                probs[epoch] = logits.double().softmax(1)[:, 1].numpy()
            curve = pd.DataFrame(curve)
            curve.to_csv(path / "development.csv", index=False)
            best = int(curve.sort_values(["f1","nll","epoch"], ascending=[False,True,True]).iloc[0].epoch)
            for rule, epoch in (("fixed30", 30), ("selected", best)):
                predictions.append(val[["clip","label","group","fold"]].assign(
                    seed=seed, rule=rule, matched_epoch=epoch, matched_p=probs[epoch],
                    matched_teacher_p=matched_teacher))
    keys = ["clip","label","group","fold","seed","rule"]
    pairs = pd.concat(predictions).merge(rich, on=keys, validate="one_to_one")
    assert len(pairs) == len(rich) == 924 * 3 * 2
    pairs["rich_teacher_p"] = expit(pairs.pop("rich_teacher_margin"))
    before = pairs.rich_p.gt(.5).eq(pairs.label)
    after = pairs.matched_p.gt(.5).eq(pairs.label)
    pairs["corrected"] = ~before & after
    pairs["introduced"] = before & ~after
    pairs.to_csv(HERE / "paired_predictions.csv.gz", index=False)
    nonviolent = pairs.query("label==0 and (corrected or introduced)")
    nonviolent.to_csv(HERE / "nonviolent_changes.csv", index=False)
    pd.concat(hints).to_csv(HERE / "teacher_margins.csv.gz", index=False)


if __name__ == "__main__":
    main()
