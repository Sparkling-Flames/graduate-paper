# 自动核验后，冻结分类器能找回多少动作？
六名源测试人员、12 次 HAPT 录制。每段以最早 96 秒无标签原始信号计算去重力加速度和角速度统计，只决定一次。下游沿用旧实验的作者处理流程，在 806 个共同动作窗上重跑六套公开权重。原生 g 与正确 SI 两种输入逐窗复现了旧预测表；另实算 SI 被误放大后的预测。测试人员未进入 UCI 单位参考或监督分类器指定的训练分割。此项为既有队列的离线流程验证。

双传感器逐窗比值规则（含固定拒判条件）在原生 g 上 12/12 自动换算，正确 SI 对照上 12/12 自动保留。ResNet-SE5 从 186/806 正确变为 767/806，600 个错转对、19 个对转错，净增 581 个。同样的 12 份正确 SI 输入下，该方法未改变任何识别结果。强单路与双路树模型也分别正确判断全部文件。仅凭本队列不能归因于陀螺的独立增益。简单加速度上四分位选择性规则在原生 g 上全送审，在 SI 上误换 4 份、送审 8 份。暂不处理待审文件时，后者使 ResNet 从 767 降到 652，118 个对转错、3 个错转对。

|架构|原值正确|自动后正确|错转对|对转错|
|---|---:|---:|---:|---:|
|DIET ResNet-SE5|186|767|600|19|
|TF-C CNN-PF|187|763|585|9|
|TF-C IMUTransformer|216|727|532|21|
|TF-C RNN|201|742|574|33|
|TF-C TS2Vec|267|758|506|15|
|TF-C TS-TCC|186|758|592|20|

[分析协议](protocol.md) · [逐录制决定](decisions.csv) · [各模型各规则汇总](scores.csv) · [逐人结果](people.csv) · [逐窗预测](windows.csv.gz) · [程序](run.py)

在数据根目录备齐 data/HAPT_source.zip、data/SwAV_HAR_public.zip、data/DAGHAR_standardized_v2.zip 和 data/published_encoders 中的六个模型、hubconf 与模型依赖后，用具备 NumPy、pandas、SciPy、scikit-learn、PyTorch 的环境执行 python -B studies/codex7_20261201/downstream/run.py。程序复用相邻 waveform.py、journal96/evaluate.py 和早期实验的 score_published.py，并逐一对照冻结预测归档。scores 的 final_correct 对送审文件按保持原值计，correct_on_auto 仅计实际自动处理窗口；人审结果未知。
