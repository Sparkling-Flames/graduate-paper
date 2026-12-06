# Sun 等（CVPR 2024）的 logit 标准化：二分类适用性核验

## 结论

这篇论文支持“师生 logit 的尺度差异值得研究”，但其逐样本、沿类别维度的 Z-score 不能直接移植到当前两个输出的暴力识别任务。忽略数值稳定项后，二分类标准化只剩教师预测类别，消除了同一预测类别中不同短片的 margin 幅度。作者代码还对学生执行相同标准化并正常反向传播；在理想的零稳定项情形，标准化学生输出在非零 margin 区域为分段常数，KD 梯度退化。

本说明仅核验公式和实现，不训练新模型，也不宣称该论文在其原多分类任务上失效。

## 可核查的来源

**论文：** Shangquan Sun, Wenqi Ren, Jingzhi Li, Rui Wang, Xiaochun Cao. 2024. *Logit Standardization in Knowledge Distillation*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 15731–15740. DOI: 10.1109/CVPR52733.2024.01489。

- [CVF 官方页面](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.html)
- [CVF 官方 PDF](https://openaccess.thecvf.com/content/CVPR2024/papers/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.pdf)，Algorithm 1、Algorithm 2 与 §4.3。
- [作者 Wenqi Ren 网站上的 PDF](https://rwenqi.github.io/resources/pdf/2024/Logit%20Standardization%20in%20Knowledge%20Distillation.pdf)，用于交叉核对 Algorithm 1 和 2；公式与 CVF 检索到的对应部分一致。
- [作者官方实现 KD.py，固定提交](https://github.com/sunshangquan/logit-standardization-KD/blob/eb569ac3783f2eed16fbc2b021101175af4fb2f2/mdistiller/distillers/KD.py)。核验提交为 `eb569ac3783f2eed16fbc2b021101175af4fb2f2`，文件 Git blob SHA 为 `0cf0578418239b9f2e4ce433fa7c795c4eea2d60`。
- [PyTorch 2.7 官方 torch.std 文档](https://docs.pytorch.org/docs/2.7/generated/torch.std.html)：默认 `correction=1`；2.0 之前同义参数名为 `unbiased=True`。

## 1. 论文公式与代码有一个需要明确的小差别

Algorithm 1 对每个样本的 K 维类别 logit 计算均值和总体标准差：

\[
\bar z=\frac1K\sum_k z_k,\quad
\sigma_{pop}(z)=\sqrt{\frac1K\sum_k(z_k-\bar z)^2},\quad
\mathcal Z(z;\tau)=\frac{z-\bar z}{\tau\sigma_{pop}(z)}.
\]

Algorithm 2 在教师和学生两侧都使用上述变换，再计算 softmax 与 KD；硬标签 CE 使用未标准化的学生 logit。

官方 `KD.py` 的 `normalize` 使用 `logit.std(dim=-1, keepdims=True)`，没有指定 `unbiased=False` 或 `correction=0`，且分母另加 `1e-7`。因此实际代码使用的是分母为 K−1 的标准差。`kd_loss` 对师生分别调用 `normalize`，再除以共享温度；学生标准差没有 `detach`。

这里“weighted standard deviation”的权重指共享基础温度的乘法因子，不是用类别预测概率计算的加权方差。

## 2. 对本项目二分类的直接推导

令任一短片的两个 logit 为 \((z_0,z_1)\)，margin 为 \(m=z_1-z_0\neq0\)。减去类别均值以后，必然有

\[
z-\bar z=(-m/2,m/2).
\]

**论文的总体标准差定义：**

\[
\sigma_{pop}=|m|/2,\qquad
\frac{z-\bar z}{\sigma_{pop}}
=(-\operatorname{sgn}m,\operatorname{sgn}m).
\]

**官方代码的 K−1 定义，暂忽略 epsilon：**

\[
\sigma_{sample}=|m|/\sqrt2,\qquad
\frac{z-\bar z}{\sigma_{sample}}
=(-\operatorname{sgn}m/\sqrt2,\operatorname{sgn}m/\sqrt2).
\]

因此两种定义分别得到固定幅度 ±1 和 ±1/√2。温度只是再除以固定 \(\tau\)，无法恢复原来的 \(|m|\)。标准化后的正类概率分别是

\[
\sigma\!\left(\frac{2\operatorname{sgn}m}{\tau}\right)
\quad\text{或}\quad
\sigma\!\left(\frac{\sqrt2\operatorname{sgn}m}{\tau}\right).
\]

不同短片只要教师预测同一类别，就收到相同目标概率。论文强调保留的是**同一短片内不同类别之间的排序**；当前项目讨论的还包括**不同短片之间的 margin 幅度和顺序**。二者不是同一种排序对象。

## 3. 学生一侧还存在梯度退化

论文与官方代码都标准化学生。如果 epsilon 为零，在 \(m>0\) 和 \(m<0\) 两个区域，学生标准化输出分别为常数，故沿 margin 的 KD 导数为零；\(m=0\) 时原无稳定项公式没有定义。硬标签 CE 仍然可以训练，不能把这一点夸大成整个网络没有梯度。

实际代码加入 \(\varepsilon=10^{-7}\)。其标准化后的 margin（尚未除以温度）为

\[
h(m)=\frac{m}{|m|/\sqrt2+\varepsilon}.
\]

对非零 \(m\) 直接求导可得

\[
h'(m)=\frac{\varepsilon}{(|m|/\sqrt2+\varepsilon)^2}.
\]

所以实际代码并非严格常数，但当 \(|m|\gg\varepsilon\) 时，它仅保留很小的幅度变化与梯度；零点附近则由稳定项显著影响行为。这是对源代码的代数分析，不是本项目新训练的实证结果，也不是该论文报告的二分类结论。

## 4. 与本轮整体尺度对照的关系

本轮只对同一外折所有训练片采用同一个正比例 \(a_f\)，即 \(m\mapsto a_fm\)。这个映射保持不同短片的有符号 margin 顺序、所有非零 margin 的相对比例，以及教师判决。Sun 等的方法则让每个短片使用由其自身类别 logit 决定的除数；二分类下该除数正比于该片自己的 \(|m|\)。

因此，本轮整体尺度控制能够检查“软化原有逐片目标”带来的影响，Sun 等的原样二分类实现会同时近乎删除这些逐片幅度差异，不能作为等价替代。论文在 CIFAR-100 和 ImageNet 上的多分类结果也不能直接证明它适合两个输出的当前学生。

若只标准化教师而不标准化学生，学生梯度的上述退化不再成立，但教师目标仍退化为由预测类别决定的固定置信度；这是另一种实验。若改为 batch 维标准化、外部固定尺度或停止标准差梯度，也都改变了原方法，不能借该论文直接宣称有效。本轮不追加这些训练。
