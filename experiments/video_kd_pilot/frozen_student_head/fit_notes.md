# 冻结表示上的两个线性读出：实现与数值核验

`fit_heads.py` 只读取已提取的训练/验证特征和原始第30轮 `best.pt`，不前向视频、不更新CNN、不重估BN，不读取209条留出片或教师目标。每个原模型得到一个32维logistic头和一个正斜率的一维margin仿射头。

## 拟合目标与选择

每条训练片的raw、flip视图各权重0.5。均值和总体标准差只在当前拟合的训练视图上计算；零标准差维使用1。拟合标准化特征后的目标为

\[
\frac{\sum_i w_i\log(1+\exp[-(2y_i-1)(\beta^Tx_i+b)])}{\sum_iw_i}
+\frac{\lambda}{2}\|\beta\|_2^2.
\]

截距不正则化，不采用类别均衡。使用float64 L-BFGS-B与解析梯度，固定最大5000次迭代、`ftol=1e-13`、`gtol=1e-8`。一维标准化系数下界为1e-8。记录完整梯度、投影梯度和边界状态，所有实际拟合的最大投影梯度小于1.25e-7。

固定候选λ为0.0001、0.001、0.01、0.1、1。在每个外层训练折内，用三折素材组划分、原始视图NLL选λ；每个内层训练部分分别拟合标准化。按三个内折等权平均NLL选最小值，1e-12内并列选更强正则。实际内折成员在所有条件和种子之间一致，逐模型保存。最终使用全部该外折训练视图重拟合，外折标签不参与选择。

CNN已经见过内层验证片的标签，因此内层成绩仅用于在这一冻结表示下选头，不能作为完整训练流程的独立验证成绩。主效果由未参与CNN训练及头拟合的外折片计算。

## 预测与部署

标准化后的32维系数按 `w_eff=beta/std`、`b_eff=b-w_eff·mean` 折叠回原特征坐标，再写入原二行线性头的 `(-w_eff/2,+w_eff/2)` 和 `(-b_eff/2,+b_eff/2)`。所有卷积与BN张量逐位保持，部署参数仍19258。linear32主预测使用折叠后的float32头。

margin_affine主预测严格使用 `a*m_original+b`，a>0，逐fold AUC严格保持。另交付数学等价的float32原结构权重；其舍入误差在 `folding_checks.csv` 单列，不能把数值舍入混入排序效应。96个新头的float64参考与float32折叠均没有分类差异，AUC也一致，最大概率差5.57e-7以内。

`predictions.csv.gz` 保留主margin、概率、float64拟合参考以及float32部署margin和概率。两种精度的差异不是两套被选择的方法。

## 独立实现核验

`verify_head_objective.py` 仅用一组随机合成数据核验，不读取项目短片：与scikit-learn采用同一目标的L2 logistic回归相比，最优目标值差4.83e-15、最大系数差3.59e-7；解析梯度与有限差分误差1.51e-7以内；标准化折叠的最大margin差3.56e-15以内。另在相反相关的一维数据上确认正系数边界及KKT投影处理正确。

全部48个backbone、96个最终头、1440个内层候选拟合均收敛。汇总证据见 `heads/optimization_audit.json`，合成核验见 `implementation_check.json`。这不替代主线程对交付权重的完整像素回放。

## 命令

```bash
python fit_heads.py --repo /path/to/graduate-paper \
  --features-root /path/to/frozen_features --output /path/to/head_fits --threads 1
```

必须先完成全部48个特征缓存。每个模型的 `inner_splits.csv`、`inner_cv.csv`、`head_coefficients.npz`、两个fit JSON、两个原结构 `.pt`、逐片预测和 `done.json` 均保留用于复核。
