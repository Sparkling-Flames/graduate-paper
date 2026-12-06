# CPU开发训练汇总器

默认只验证完整运行并报告进度，不输出不完整矩阵的性能表。

```bash
python experiments/video_kd_pilot/cloud_followup_20261206/fit_analysis/aggregate.py --repo . --cloud-root experiments/video_kd_pilot/cloud_followup_20261206 --output /tmp/kd_recomputed
python experiments/video_kd_pilot/cloud_followup_20261206/fit_analysis/aggregate.py --repo . --cloud-root experiments/video_kd_pilot/cloud_followup_20261206 --output /tmp/kd_recomputed --stage weights
python experiments/video_kd_pilot/cloud_followup_20261206/fit_analysis/aggregate.py --repo . --cloud-root experiments/video_kd_pilot/cloud_followup_20261206 --output /tmp/kd_recomputed --stage all
```

- 默认：写 `inventory.csv`、`excluded_runs.csv`、`completion.json`，列出缺少的运行。
- `weights`：必须完成CE、C1教师λ=0.1/0.25/0.5各四折，共16个60轮运行；完成后输出到 `weights/`。
- `all`：还须完成 `C01_lambda05`、`centered_feature_beta1`各四折，共24个运行；完成后输出到 `all/`。

仅发现 `weight_grid/*/config.json` 与 `intervention_grid/*/config.json`；不遍历集成检查目录。干预运行目录名包含上述条件名即可，折号与种子从config读取。未满足60轮、七个预定检查点的运行不纳入。

以上命令从仓库根目录运行，显式传入三个路径；输出根目录下的 `weights/` 与 `all/` 保存相应阶段结果。使用安装了PyTorch、NumPy、pandas、SciPy、scikit-learn及threadpoolctl的Python。汇总进程只使用一个计算线程，避免与正在进行的训练争用。

汇总前核查：924条开发片及80个素材组与仓库清单一致；训练/验证素材组分离；同折同种子的学生初始化、批次和翻转流、像素及标签、运行实现和环境一致；部署检查点实数参数为19,258；逐片概率能重算每轮F1/AUC/NLL和记录的选轮。投影训练参数另列。

权重核验只要求并读取 `best.pt` 和 `epoch_30.pt`；特征模型另核查 `best_projection.pt`。全部七点的逐片预测保留，不要求其他轮次的学生权重或 `last.pt` 已归档。特征实验的best/last投影是单独的训练辅助产物。重训必须使用新输出目录，不以裁减后的归档目录当作可续训缓存。

结果同时给出统一30轮与各运行独立选轮、逐折与四折等权均值、相对本轮CPU CE和C1 λ=0.5的配对得失、高置信错误恢复、组集中度及折内素材组条件重抽区间。所有结果均为**一个种子的探索性开发实验**；各自选轮分数有开发选择偏差，重抽区间不包含训练或选轮不确定性。不会混入旧GPU结果。
