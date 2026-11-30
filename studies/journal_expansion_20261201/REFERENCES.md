# 核查过的原始文献与官方来源

1. Bradwell, K. R., Wooldridge, J. T., Amor, B., et al. (2022). **Harmonizing units and values of quantitative data elements in a very large nationally pooled electronic health record (EHR) dataset.** *Journal of the American Medical Informatics Association*, 29(7), 1172–1182. DOI: 10.1093/jamia/ocac054. [Publisher](https://academic.oup.com/jamia/article/29/7/1172/6569865) · [Publisher PDF](https://academic.oup.com/jamia/article-pdf/29/7/1172/44062146/ocac054.pdf) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9196692/). 相关性：候选单位与分布核验是已有思想；本项目的迁移价值应建立在IMU的运动、处理和来源结构上。

2. Rekatsinas, T., Chu, X., Ilyas, I. F., & Ré, C. (2017). **HoloClean: Holistic Data Repairs with Probabilistic Inference.** *Proceedings of the VLDB Endowment*, 10(11), 1190–1201. DOI: 10.14778/3137628.3137631. [Official PDF](https://www.vldb.org/pvldb/vol10/p1190-rekatsinas.pdf). 相关性：将约束、外部信息和统计证据结合用于数据修复；来源一致性是可迁移的结构，需检验例外传播。

3. Geifman, Y., & El-Yaniv, R. (2019). **SelectiveNet: A Deep Neural Network with an Integrated Reject Option.** *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97, 2151–2159. [Proceedings](https://proceedings.mlr.press/v97/geifman19a.html) · [Official PDF](https://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf). 相关性：带拒判的选择性预测及风险-覆盖权衡；本项目不声称发明拒判。

4. Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V., Lakshminarayanan, B., & Snoek, J. (2019). **Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift.** *Advances in Neural Information Processing Systems*, 32. [Proceedings](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html) · [Official PDF](https://proceedings.neurips.cc/paper_files/paper/2019/file/8558cb408c1d76621371888657d2eb1d-Paper.pdf). 相关性：域偏移下模型置信输出的局限；本项目给出极低运动条件的具体证据。

5. Napoli, O., Duarte, D., Alves, P., Palo Soto, D. H., de Oliveira, H. E., Rocha, A., Boccato, L., & Borin, E. (2024). **A benchmark for domain adaptation and generalization in smartphone-based human activity recognition.** *Scientific Data*, 11, 1192. DOI: 10.1038/s41597-024-03951-4. [Official PDF](https://www.nature.com/articles/s41597-024-03951-4.pdf) · [DAGHAR data](https://zenodo.org/records/13987073). 相关性：本项目源数据和标准化管线的基础。

6. Woo, Y., Hwang, S., Oh, S., Kang, M., Lee, S., Kim, J., Cha, J., & Kim, K. K. (2026). **Human Activity Recognition Dataset for Pedestrians with Mobility Disabilities.** *Scientific Data*, 13, 211. DOI: 10.1038/s41597-025-06527-y. [Official PDF](https://www.nature.com/articles/s41597-025-06527-y.pdf) · [Official dataset](https://zenodo.org/records/7939223). 相关性：HAR-PMD包含模拟辅助移动条件；论文说明参与者并非残障患者，不外推为真实患者临床验证。文章发表于2026年，不把DOI中的2025当发表年。

7. Android Open Source Project. **Sensor types: linear acceleration, gravity and rotation sensors.** 官方持续更新技术文档，访问2026-12-01。[Official documentation](https://source.android.com/docs/core/interaction/sensors/sensor-types). 相关性：系统LAcc为组合/虚拟传感器，不能简单视作独立于gyro的原始测量。该文档不是本实验具体设备内部实现的直接证明。

8. China Computer Federation (2026). **第七版《中国计算机学会推荐国际学术会议和期刊目录》**。[正式发布](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [原目录PDF高校镜像](https://kyc.lsu.edu.cn/_upload/article/files/20/77/2cbaa3754eb9aff9ed74cafed8ff/23a8de02-594c-445f-b084-69b0193c05b3.pdf)。目录中TOSN、CCF TPCI为B，PMC为C。CCF官方PCC2026征稿也注明[TPCI为B类](https://hhme.ccf.org.cn/ZGTZ_PCC_Eng.html)。

9. Springer Nature. **CCF Transactions on Pervasive Computing and Interaction: Aims and Scope.** 官方期刊说明，访问2026-12-01。[Scope](https://link.springer.com/journal/42486/aims-and-scope)。Elsevier. **Pervasive and Mobile Computing: Aims and Scope.** 同日访问。[Scope](https://shop.elsevier.com/journals/pervasive-and-mobile-computing/1574-1192)。主题匹配依据包括mobile sensing、wearable computing、activity recognition与pervasive systems；不据此预测录用概率。

这些文献提供方法谱系和事实背景。本轮具体数字来自各实验目录的实际输出，不将文献当作本项目结果的替代来源。
