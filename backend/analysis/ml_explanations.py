## Removed unused constant ML_TOOL_INFO

CONFUSION_MATRIX_EXPLANATION = """
混淆矩阵是评估分类模型性能的关键工具，用于比较预测类别与实际类别。

每个单元格表示：
- 行：实际类别；列：预测类别
- 值：每种组合的样本数量和百分比

理想情况下，对角线上的值（正确预测）应该高，非对角线上的值应该低。

通过分析混淆矩阵，你可以识别模型在哪些类别上表现良好或不佳，从而指导数据或模型改进。
"""

CLASSIFICATION_REPORT_EXPLANATION = """
分类报告汇总了每个类别的指标：

1. Precision（精确率）: TP / (TP + FP)
   - 每个类别的正例预测有多准确

2. Recall（召回率）: TP / (TP + FN)
   - 模型识别每个类别的完整程度

3. F1-score（F1分数）: Precision 和 Recall 的调和平均数
   - 平衡精确率和召回率

4. Support（支持数）: 每个类别的真实样本数量

5. Accuracy（准确率）: 总体正确预测比例（显示在末尾）

6. Macro Avg（宏平均）: 跨类别的简单平均

7. Weighted Avg（加权平均）: 按类别支持数加权的平均

这些指标有助于评估类别级别的行为，特别是对于不平衡数据集。
"""

FEATURE_IMPORTANCE_EXPLANATION = """
特征重要性表示每个特征对预测的影响程度。

对于树模型（Random Forest、Decision Tree、XGBoost）：
- 分数反映使用该特征进行分裂的频率和有效性
- 分数越高表示影响越大

使用场景：
1. 识别关键预测因子
2. 执行特征选择以简化模型
3. 诊断数据问题或意外信号

注意：重要性不代表因果关系；排名靠前的特征可能与其他特征相关。
"""

REGRESSION_METRICS_EXPLANATION = """
关键回归指标：

1. Mean Squared Error (MSE，均方误差): 预测值与真实值之间差异的平方平均值
   - 越低越好；完美预测的 MSE = 0
   - 单位是目标变量的平方

2. Coefficient of Determination (R²，决定系数): 解释的方差比例
   - 通常在 0 到 1 之间；1 表示完美拟合
   - 可以为负，表示比预测均值还差

3. Residual Plot（残差图）: 显示预测值与真实值之间的差异（残差）
   - 理想情况下残差应随机分布在 0 附近
   - 有助于检测非线性、异方差等问题

综合使用这些指标来评估模型的适用性和性能。
"""

SHAP_FEATURE_IMPORTANCE_EXPLANATION = """
SHAP 特征重要性图显示每个特征对预测的平均绝对贡献。

- 每个条形代表一个特征
- 条形长度是平均绝对 SHAP 值（对预测的平均影响）
- 特征按重要性从高到低排序

这有助于识别哪些特征驱动预测，并为特征工程或模型调优提供信息。
对于线性回归，SHAP 值对应系数（考虑了缩放）。正 SHAP 值增加预测，负 SHAP 值减少预测。
"""

SHAP_DEPENDENCE_PLOT_EXPLANATION = """
SHAP 依赖图显示所选特征的值如何影响其 SHAP 值（对预测的影响）。

- X 轴：特征值
- Y 轴：SHAP 值
- 每个点代表一个样本
- 颜色编码特征值大小（红色 = 较高，蓝色 = 较低）

使用它可以观察：
1. 关系是线性的、单调的还是复杂的
2. 特征具有正面或负面影响的范围
3. 预测急剧变化的潜在阈值

对于线性回归，图通常是一条直线，斜率与系数匹配。
"""

LINEAR_REGRESSION_FEATURE_IMPORTANCE_EXPLANATION = """
对于线性回归，特征重要性来源于系数的绝对值。
绝对值越大表示对预测的影响越大。
注意这忽略了特征缩放；应结合特征的含义和尺度来解释。
"""

## Removed unused constant XGBOOST_LABEL_ENCODING_EXPLANATION
