"""Join the visual inspection notes to out-of-fold teacher and student decisions."""
import pandas as pd
from scipy.special import expit

from replay import CONDITIONS, HERE, PILOT, blob


def main():
    data = pd.read_csv(blob("analysis/results/predictions_fixed30.csv.gz"), compression="gzip")
    negatives = data[data.condition.isin(CONDITIONS) & data.label.eq(0)]
    wide = negatives.pivot(index=["clip", "group", "fold"], columns=["condition", "seed"], values="p")
    assert wide.shape == (340, 12) and wide.notna().all().all()
    persistent = wide[(wide > .5).all(axis=1)]
    cases = persistent.T.groupby(level="condition").mean().T.add_suffix("_student_mean_p").reset_index()
    cases["id"] = cases["clip"].str.extract(r"NV_(\d+)")[0].astype(int)
    notes = pd.read_csv(HERE / "visual_notes.csv")
    assert len(cases) == len(notes) == 49 and set(cases.id) == set(notes.id)
    teacher = pd.read_csv(PILOT / "pretrained_teacher/teacher_logits.csv.gz").query("clip_fold == fold")
    cases = cases.merge(notes, on="id", validate="one_to_one").merge(
        teacher[["clip", "fold", "raw"]], on=["clip", "fold"], validate="one_to_one")
    assert len(cases) == 49
    cases["C1_teacher_p"] = expit(cases.pop("raw"))
    matched = pd.read_csv(PILOT / "matched_student/teacher_margins.csv.gz").query("clip_fold == fold")
    cases = cases.merge(matched[["clip", "fold", "raw"]], on=["clip", "fold"], validate="one_to_one")
    cases["same_input_teacher_p"] = expit(cases.pop("raw"))
    assert len(cases) == 49
    cases.sort_values(["group", "id"]).to_csv(HERE / "nonviolent_content.csv", index=False)
    print(cases.groupby("category").agg(clips=("clip", "size"), groups=("group", "nunique"),
                                        teacher_correct=("C1_teacher_p", lambda p: (p <= .5).sum())))


if __name__ == "__main__":
    main()
