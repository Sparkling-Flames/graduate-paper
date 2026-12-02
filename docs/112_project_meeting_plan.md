# Knowledge Distillation for Lightweight Human Activity Recognition

**Project #112 · Project discussion and initial plan**

### Project idea

A phone can recognise activities such as walking or climbing stairs from its motion sensors. My question is whether training a small model with help from a larger model improves recognition for a person it has never seen. Only the small model runs at inference time.

I propose using the same 1,126-parameter 1D CNN in three conditions. It learns from the recorded activity label, from a smoothed label, or from the probabilities predicted by a 12,166-parameter teacher. Label smoothing is an important comparison because it gives the student a softer target without requiring a teacher. I will compare macro-F1 across activities, examine results for individual participants, and report model size and single-window CPU latency.

### Dataset choices

| Dataset | What it contributes | Proposed role |
|---|---|---|
| UCI HAR | 30 participants, six activities, waist-mounted smartphone at 50 Hz | Main benchmark. Its official participant split supports comparison on unseen people. |
| MotionSense | 24 participants, six activities, front-pocket iPhone at 50 Hz | Second dataset. Repeated recordings let me compare two versus four training participants while keeping labelled recording time fixed. |
| PAMAP2 | Nine participants, with inertial sensors on the wrist, chest and ankle at 100 Hz | Candidate reviewed. It suits a separate question about whether several body locations can teach a wrist-only model. |

I propose using UCI HAR and MotionSense for the dissertation. Both address phone-based recognition with public recordings and require no new data collection. [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [MotionSense](https://github.com/mmalekzadeh/motion-sense) · [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)

### What the preliminary runs suggest

On the nine UCI HAR test participants, the teacher scored 91.83% macro-F1. The small student reached 89.98% with hard labels, 91.07% with label smoothing and 89.76% with output distillation. A separate comparison using the teacher’s intermediate features changed rank across participant splits. This makes the reliability of a gain across people a worthwhile part of the study. [UCI benchmark](../experiments/uci_kd_thesis/正式测试结果.md) · [Feature comparison](../experiments/uci_feature_kd/holdout_results/结论.md)

In a MotionSense pilot, both students improved by about six to seven percentage points when the same 6.144 minutes of labelled recording came from four people instead of two. Label smoothing scored higher at both coverage levels. [MotionSense pilot](../experiments/motionsense_fixed_duration/README.md)

### Initial work plan

![Twelve active weeks of parallel research and dissertation writing, with core chapters in week 8 and a full draft in week 10.](112_project_gantt.png)

| Active weeks | Research and learning | Dissertation milestone |
|---|---|---|
| 1–2 | Read the dataset descriptions and a core distillation paper. Trace one UCI sensor window through the model and reproduce a baseline run. | In week 1, draft a page explaining the problem and research question. By week 2, add a short account of relevant work and the rationale for choosing the datasets. |
| 3–4 | Run the same UCI student with hard labels, label smoothing and teacher outputs using one paired seed. | Draft the methods section. Draw the teacher–student diagram and explain who supplies the training data, who determines the stopping epoch and who is used for evaluation. |
| 5–6 | Rebuild the UCI results table from saved predictions. Check variation across seeds and participants, common errors, model size and CPU latency. | Finish the UCI results section, including the performance–cost table and an interpretation of the strongest simple baseline. |
| 7–8 | Reproduce the fixed-duration MotionSense comparison and check the UCI feature-distillation result across participant splits. | Write the MotionSense results and the discussion of participant coverage, overfitting and limits. Circulate the core chapters for feedback. |
| 9–10 | Resolve discrepancies between the text, figures and experiment records. | Finish the abstract and conclusion. Deliver a complete first draft by the end of week 10. |
| 11–12 | Address feedback and verify that the archived scripts reproduce the reported tables. | Revise the full draft, check citations and captions, and prepare the dissertation and experiment package for submission. |

The schedule counts 12 active weeks, pausing over the winter break. The final submission date follows the course timetable.

**Would UCI HAR as the main benchmark and MotionSense as a focused follow-up give the project the right scope?**
