"""Freeze archived fixed30 students and cache their exact 32D head inputs.

Training raw/flip and validation raw are kept separately. No optimization,
BatchNorm refresh, held-out pixels, or validation augmentation is performed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
import torch

CONDITIONS = ("CE", "C1", "scaled_C1", "C01")
SEEDS = (20261121, 20261122, 20261123)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def capture(model, images, flip=False):
    features, logits = [], []
    handle = model.head.register_forward_pre_hook(
        lambda module, args: features.append(args[0].detach().cpu().clone()))
    try:
        for batch in images.split(32):
            if flip:
                batch = batch.flip([3])
            logits.append(model(batch).cpu())
    finally:
        handle.remove()
    h, z = torch.cat(features), torch.cat(logits)
    assert h.shape == (len(images), 32) and torch.isfinite(h).all()
    # Reapply exactly the archived float32 head to its captured inputs.
    replay = torch.cat([model.head(b).cpu() for b in h.split(32)])
    error = float((replay-z).abs().max())
    assert error <= 2e-6
    return h.numpy(), z.numpy(), error

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--pixels", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    repo, pixels_path, out = [p.resolve() for p in (args.repo, args.pixels, args.output)]
    pilot = repo/"experiments/video_kd_pilot"
    source = pilot/"teacher_scale_control"
    sys.path.insert(0, str(pilot/"cloud_followup_20261206/training_extension"))
    from fixed_student_kd import reference_module, _state_hash, _tensor_hash
    reference = reference_module(repo)
    torch.set_num_threads(args.threads)
    manifest = pd.read_csv(pilot/"grouped_v2/manifest.csv")
    dev = manifest[manifest.dataset.eq("rlvs_full") & manifest.fold.ge(0)].copy()
    assert len(dev) == 924 and dev.group.nunique() == 80
    assert dev.groupby("group").fold.nunique().eq(1).all()
    pixel_audit = json.loads((pixels_path.parent/"input_reuse_audit.json").read_text())
    assert pixel_audit["pixel_hashes_matching_previous_cloud"] == 924
    cache = np.load(pixels_path, mmap_mode="r", allow_pickle=False)
    assert cache.shape == (2000,8,64,64,3) and cache.dtype == np.uint8
    out.mkdir(parents=True, exist_ok=True)
    records, start = [], time.monotonic()
    for fold in range(4):
        tr, va = dev[dev.fold.ne(fold)].copy(), dev[dev.fold.eq(fold)].copy()
        train_x = torch.from_numpy(cache[tr["index"].to_numpy()])
        val_x = torch.from_numpy(cache[va["index"].to_numpy()])
        inputs = {"train_x":_tensor_hash(train_x), "val_x":_tensor_hash(val_x),
                  "train_y":_tensor_hash(torch.tensor(tr.label.to_numpy(),dtype=torch.int64)),
                  "val_y":_tensor_hash(torch.tensor(va.label.to_numpy(),dtype=torch.int64))}
        member = pd.concat([tr.assign(role="train"),va.assign(role="val")],ignore_index=True)
        columns = ["clip","index","label","group","fold","role"]
        member = member[columns]
        for seed in SEEDS:
            for condition in CONDITIONS:
                name = f"fold{fold}_{condition}_seed{seed}"
                parent = source/"fits"/name
                cfg = json.loads((parent/"config.json").read_text())
                assert cfg["config"]["epochs"] == 30 and cfg["config"]["selection_epochs"] == [30]
                assert cfg["seed"] == seed and cfg["provenance"]["fold"] == fold
                assert all(cfg["inputs_sha256"][k] == v for k,v in inputs.items())
                pd.testing.assert_frame_equal(member, pd.read_csv(parent/"membership.csv"), check_dtype=False)
                state = torch.load(parent/"best.pt", map_location="cpu", weights_only=True)
                model = reference.Model(8).to(memory_format=torch.channels_last_3d)
                model.load_state_dict(state, strict=True)
                model.eval().requires_grad_(False)
                assert sum(p.numel() for p in model.parameters()) == 19258
                before = _state_hash(model.state_dict())
                xtr,ztr,err1 = capture(model,train_x)
                xfl,zfl,err2 = capture(model,train_x,True)
                xva,zva,err3 = capture(model,val_x)
                assert before == _state_hash(model.state_dict())
                old = pd.read_csv(parent/"validation_predictions.csv.gz")
                old = old.set_index("clip", verify_integrity=True).loc[va["clip"]]
                assert old.epoch.eq(30).all()
                p = torch.from_numpy(zva).double().softmax(1)[:,1].numpy()
                dp = np.abs(p-old.p.to_numpy())
                changes = int(np.count_nonzero((p>.5)!=(old.p.to_numpy()>.5)))
                assert changes == 0 and dp.max() <= 2e-6
                folder = out/name
                folder.mkdir(parents=True, exist_ok=True)
                values = dict(train_raw=xtr,train_flip=xfl,val_raw=xva,
                              train_logits_raw=ztr,train_logits_flip=zfl,val_logits_raw=zva)
                for role, rows in [("train",tr),("val",va)]:
                    values.update({f"{role}_indices":rows["index"].to_numpy(dtype=np.int64),
                                   f"{role}_y":rows.label.to_numpy(dtype=np.int64),
                                   f"{role}_group":rows.group.to_numpy(dtype=np.int64),
                                   f"{role}_clip":rows["clip"].to_numpy(dtype=str)})
                np.savez_compressed(folder/"features.npz", **values)
                member.to_csv(folder/"membership.csv",index=False)
                record = dict(fold=fold,seed=seed,condition=condition,parent_run=str(parent),
                              parent_weight_sha256=sha(parent/"best.pt"),original_state_sha256=before,
                              feature_sha256=sha(folder/"features.npz"),train_clips=len(tr),val_clips=len(va),
                              features=32,student_parameters=19258,bn_updated=False,backbone_updated=False,
                              validation_flip_computed=False,heldout_pixels_read=False,
                              original_decision_differences=changes,max_original_probability_difference=float(dp.max()),
                              max_feature_head_replay_logit_difference=max(err1,err2,err3),inputs_sha256=inputs)
                (folder/"config.json").write_text(json.dumps(record,indent=2)+"\n")
                records.append(record)
                if len(records)%12 == 0:
                    print(json.dumps({"completed":len(records),"required":48,"seconds":time.monotonic()-start}),flush=True)
                del model, state
        del train_x, val_x
    pd.DataFrame([{k:v for k,v in row.items() if k!="inputs_sha256"} for row in records]).to_csv(out/"feature_audit.csv",index=False)
    scope=dict(models=len(records),feature_dimension=32,development_clips=924,groups=80,
               source_commit="fdeb73d95aae5043539f9df325487957af843e17",source_pr=2,
               conditions=list(CONDITIONS),seeds=list(SEEDS),folds=list(range(4)),
               bn="archived train-only BN statistics; eval throughout, no refresh",
               views="train raw and horizontal flip; validation raw only",student_frozen=True,
               heldout_or_external_pixels_read=False,epochs_of_archived_models=30,
               extraction="canonical head forward pre-hook; no altered forward function",
               script_sha256=sha(Path(__file__)),canonical_source_sha256=sha(pilot/"train.py"),
               torch=torch.__version__,threads=args.threads,seconds=time.monotonic()-start,
               saved_validation_decisions=sum(r["val_clips"] for r in records),
               saved_validation_decision_differences=sum(r["original_decision_differences"] for r in records),
               max_original_probability_difference=max(r["max_original_probability_difference"] for r in records))
    (out/"provenance.json").write_text(json.dumps(scope,indent=2)+"\n")
    print(json.dumps(scope,indent=2),flush=True)

if __name__ == "__main__":
    main()
