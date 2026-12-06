# 分别选轮、决策阈值与训练来源的补测

本轮是对既有模型与已使用评价集的追问。固定素材组、标签口径、网络、训练种子、优化器、训练视图、教师权重和交换映射。保留原论文表，补测数据单列。

1. **同等训练机会。** RLVS 四折、三个种子，每个组合跑 CE、LS、KD 和三张交换表，共 72 次训练。每个学生都训练至 60 轮，在第 5、10、15、20、30、45、60 轮用原训练片及翻转视图刷新 BatchNorm。每个运行单独按本折 RLVS 验证 macro-F1 选轮，同分先选较低验证 NLL，再选较早轮次。保存第 15 轮和所选权重对应的源验证、RLVS 内部及 OWF 外测逐片分数。第 15 轮分数须与旧主表的归档预测逐片吻合。
2. **阈值。** 先保留默认 argmax，再用本折 RLVS 验证标签选择使 macro-F1 最大的切点，直接移到 OWF。额外对 OWF 的 563 片、41 素材组分五折，用另外四折的标签为每个模型定阈值，汇总五折未参与阈值拟合的预测。并列最优取最接近 0.5 的候选。后者估计有目标域标注时的决策表现；AUC 始终基于原始连续分数。
3. **改用 OWF 自身训练。** 沿用已冻结的 OWF 第 20 轮、dropout 0.2、四折教师、三个种子。CE 直接用原冻结权重，其他五种配置（含三种交换映射）新增 60 次拟合。评价集为原 OWF 内部 60 片、6 组。该结果与 RLVS 模型迁移到 OWF 全部 563 片回答不同问题。
4. **来源与不确定性。** 以相同组重抽全部配对模型，2,000 次，计入两类皆存在的重复。区间固定训练样本、模型、种子、映射和选轮规则。时序探针只看 RLVS 开发验证片，比较正常输入、中央帧重复、固定打乱帧序的结果。

在仓库根目录按顺序用共享 GPU 解释器运行。

```powershell
$py = 'D:/Envs/pytorch-gpu/Scripts/python.exe'
$exp = 'experiments/video_kd_pilot/epoch_threshold_review'
& $py -B "$exp/extend.py"
& $py -B "$exp/owf_native.py"
& $py -B "$exp/score.py" --original
& $py -B "$exp/score.py"
& $py -B "$exp/contrasts.py"
& $py -B "$exp/temporal_probe.py"
& $py -B "$exp/plot_epochs.py"
```

[结果解读与答辩依据](../../../docs/本科112_第15轮与跨库阈值质疑复核.md)。`fits/<fold>/<method>_<seed>/development.csv` 保存七个候选轮的同口径验证成绩，`evaluation.csv.gz` 保存所选轮次、素材组和逐片概率。底层训练器 `done.json` 的 `selected_epoch` 使用未重估 BatchNorm 的逐轮曲线，复现本文所选模型请按 `evaluation.csv.gz` 中的 `epoch` 取检查点并调用 `refresh_bn`。
