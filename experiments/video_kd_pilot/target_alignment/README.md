# 同类交换教师提示的配对实验

[研究方向与本轮实测（Word）](../../../docs/本科112_轻量视频蒸馏的排序与分类.docx) · [训练前协议](protocol.md)

扩充 RLVS 的一个冻结教师提供正常与翻转两组 logits。交换组按真类置换整对输出，共 3 套映射 × 3 个种子。原 CE、LS、KD 和教师预测来自 [rlvs_expansion](../rlvs_expansion/README.md)。本轮新训练九个 30 轮学生，外测未调阈值。

| 正常 KD 减交换 KD | AUC 差 | 类内 Spearman 差 | macro-F1 差（百分点） |
|---|---:|---:|---:|
| RLVS 新测试 | +0.0227 | +0.077 | +2.91 |
| OWF | +0.0207 | +0.132 | −1.32 |
| Hockey | −0.0007 | +0.067 | −12.79 |

OWF 主比较有 7/9 个配对为正，按学生种子分别平均为 −0.0018、+0.0379、+0.0259。补充区间按真类内十个编号一块，配对重抽 2,000 次，固定所有权重和映射，得到 [−0.0160, +0.0531]。同库 RLVS 的 AUC 有 9/9 个配对为正。Hockey 上排序更像教师，但正确标签的 AUC 均值近乎相同。胜出次数共享相同测试视频与正常 KD 参照。

在仓库根目录使用共享 GPU 环境：

```powershell
D:/Envs/pytorch-gpu/Scripts/python.exe -B experiments/video_kd_pilot/target_alignment/run.py
D:/Envs/pytorch-gpu/Scripts/python.exe -B experiments/video_kd_pilot/target_alignment/uncertainty.py
```

每条训练片的接收与提供关系在 [donors.csv](donors.csv)。三个映射编号目录内按种子存储 best.pt、last.pt、曲线和选轮记录。训练器将损失记作 kd，交换条件由目录编号标识。mapping=0 表示原模型；指标和配对表覆盖全部模型及三个目标。[逐片预测](predictions.csv) · [逐模型指标](scores.csv) · [配对差](paired.csv) · [OWF 条件区间](owf_auc_intervals.csv)
