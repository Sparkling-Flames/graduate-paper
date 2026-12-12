# Independent audit of the archived classifier predictions

Date: 2026-12-02. Source commit: `a0b7f45daa7b51e890f826b658fbafd2b90312f6`.

This is a **post hoc reviewer audit** of the already reported ExtraSensory sample. It adds no independent recordings, fitted models, or data collection. All input files are public repository artifacts. We will not alter the original tables.

1. Recompute all archived per-split model metrics, split counts, paired changes, and seed-1 agreements from the public predictions.
2. Compare harmonized acceleration-only and scale-invariant-plus-context baselines against the complete harmonized classifier. Existing predictions are used without model selection or refitting.
3. Project the 15 joint labels onto their six activity labels (the part before `+`). This scores the *same* 15-class models on activity correctness; it is not a newly trained six-class model. Record class-level errors and whether unit changes help activity or merely change context predictions.
4. Use fixed-model paired participant bootstrap (5,000 draws, seed 20261202) for these comparisons. Bootstrap intervals describe variation in the sampled target participants conditional on the fitted models and selected cohort; they do not include training, sample selection, or platform uncertainty. Report per-person improvements, harms, and ties as well as pooled scores.
5. Recompute downstream automatic-routing results from public per-person counts. Compare against provenance lookup and leaving native values unchanged. Do not infer per-window label statistics absent from the released routing results.
6. Report all five principal split settings, rather than selecting favorable ones. Compare the full 20 archived tree seeds without treating seeds as new people or replications.

The experiment cannot establish the frequency of unit faults in other pipelines, recover the original paper's undisclosed test rows, measure review time, or validate any new unit detector.
