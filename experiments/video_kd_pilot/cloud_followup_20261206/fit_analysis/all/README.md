# CPU配对开发实验：all

本表纳入24个完整60轮运行。学生推理模型均为19,258参数，四折、一个种子20261121。所有指标来自924条开发片、80个素材组；未纳入1轮集成检查、209条内部留出或外库评价。

## 四折等权指标

| rule | method | f1_percent | auc | nll | accuracy_percent | recall0_percent | recall1_percent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed30 | C01_lambda05 | 76.9453 | 0.8746 | 0.4772 | 80.0174 | 66.2004 | 87.9951 |
| fixed30 | C1_lambda0.1 | 77.8921 | 0.8874 | 0.4979 | 80.6453 | 68.7996 | 87.7130 |
| fixed30 | C1_lambda0.25 | 77.5733 | 0.8708 | 0.5482 | 80.5150 | 69.0377 | 86.9721 |
| fixed30 | C1_lambda0.5 | 78.6428 | 0.8848 | 0.5377 | 81.6323 | 68.4821 | 89.5101 |
| fixed30 | CE | 76.5670 | 0.8562 | 0.5640 | 79.4980 | 67.9266 | 86.5079 |
| fixed30 | centered_feature_beta1 | 75.9645 | 0.8415 | 0.5520 | 79.0204 | 65.8532 | 87.4559 |
| selected | C01_lambda05 | 80.6074 | 0.8980 | 0.4418 | 82.9844 | 73.6012 | 88.6854 |
| selected | C1_lambda0.1 | 79.3289 | 0.8804 | 0.4819 | 81.8904 | 70.8234 | 88.6625 |
| selected | C1_lambda0.25 | 80.3165 | 0.8844 | 0.5412 | 82.8738 | 72.5496 | 88.5625 |
| selected | C1_lambda0.5 | 80.3802 | 0.8934 | 0.5417 | 82.8632 | 71.9345 | 89.8306 |
| selected | CE | 78.9404 | 0.8664 | 0.4975 | 81.1814 | 73.7599 | 85.7387 |
| selected | centered_feature_beta1 | 79.7877 | 0.8807 | 0.5032 | 82.1901 | 73.1151 | 88.0328 |

## 相对CPU CE的判断变化

| rule | method | corrected | introduced | net_correct | high_conf_reference_wrong | high_conf_wrong_corrected |
| --- | --- | --- | --- | --- | --- | --- |
| fixed30 | C01_lambda05 | 49 | 44 | 5 | 46 | 2 |
| fixed30 | C1_lambda0.1 | 44 | 34 | 10 | 46 | 3 |
| fixed30 | C1_lambda0.25 | 47 | 37 | 10 | 46 | 2 |
| fixed30 | C1_lambda0.5 | 57 | 37 | 20 | 46 | 3 |
| fixed30 | centered_feature_beta1 | 41 | 46 | -5 | 46 | 1 |
| selected | C01_lambda05 | 56 | 39 | 17 | 37 | 2 |
| selected | C1_lambda0.1 | 37 | 31 | 6 | 37 | 0 |
| selected | C1_lambda0.25 | 56 | 40 | 16 | 37 | 4 |
| selected | C1_lambda0.5 | 55 | 39 | 16 | 37 | 3 |
| selected | centered_feature_beta1 | 43 | 35 | 8 | 37 | 2 |

每条开发片在每种方法下只由对应外层验证模型预测一次，因此本表计数合计924次判断。高置信错误指相应参照模型 `max(p,1-p)>=0.95` 且判错。另一个参照C1 λ=0.5的完整对照在CSV中。教师可纠正子集统一以既有C=1教师判决定义，避免不同干预改变分母。

## 解释边界

- `fixed30`统一第30轮；`selected`各运行在同七个候选轮次按验证F1、NLL、较早轮次依次选轮。后者既用于选择又用于报告，因此是开发选模成绩，不是无偏测试成绩。
- 这是单种子的探索性筛查。四折不是四个独立种子；组重抽区间不包含重新训练、随机种子或重新选轮的不确定性。
- 所有比较使用本轮同CPU、float32的CE及λ=0.5锚点，不能把不同运行环境产生的差异归因于干预。
- 主均值按外层折等权，不是把924条预测合并后另算一个F1。纠错数量则跨折相加。`mean_and_fold_sd.csv`中的标准差描述四折差异，不是重复训练不确定性。
- `paired_intervals.csv`使用折内素材组配对重抽，固定网络与已选轮次；F1、accuracy、recall差值单位为百分点，NLL差值负数表示改善。
- 特征干预的32→512投影有16,384个训练参数，已单独记录；投影不进入部署学生，不能隐藏训练成本，也不能误计为学生推理参数。
- 交付的模型权重口径为每个运行的 `best.pt` 与 `epoch_30.pt`，保留全部七个预定检查点的逐片预测。特征实验另保留best/last投影权重。不声称全部七个轮次的学生权重或 `last.pt` 已归档；如需重训，使用新输出目录。
- 组集中度按原始计数描述，组大小不同。不要据此事后删除净恶化组或选择性汇报正例。

## 复算

```bash
python experiments/video_kd_pilot/cloud_followup_20261206/fit_analysis/aggregate.py --repo . --cloud-root experiments/video_kd_pilot/cloud_followup_20261206 --output /tmp/kd_recomputed --stage all
```

输入检查、每轮指标、逐片输出、配对错误数、素材组效应和条件区间均已保存。完整性与配对核验见 `run_provenance.csv`、`pairing_checks.csv` 和 `scope.json`。
