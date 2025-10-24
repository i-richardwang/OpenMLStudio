## Removed unused constant ML_TOOL_INFO

CONFUSION_MATRIX_EXPLANATION = """
The confusion matrix is a key tool to evaluate classification model performance. It compares predicted versus actual classes.

Each cell indicates:
- Rows: actual classes; Columns: predicted classes
- Values: sample counts and percentages for each combination

Ideally, diagonal values (correct predictions) should be high and off-diagonals low.

By analyzing the matrix, you can identify classes where the model performs well or poorly and guide data or model improvements.
"""

CLASSIFICATION_REPORT_EXPLANATION = """
The classification report summarizes per-class metrics:

1. Precision: TP / (TP + FP)
   - How accurate positive predictions are for each class

2. Recall: TP / (TP + FN)
   - How completely the model identifies each class

3. F1-score: harmonic mean of Precision and Recall
   - Balances precision and recall

4. Support: number of true instances for each class

5. Accuracy: overall correct predictions (shown at the end)

6. Macro Avg: simple average across classes

7. Weighted Avg: average weighted by class support

These help evaluate class-wise behavior, especially for imbalanced datasets.
"""

FEATURE_IMPORTANCE_EXPLANATION = """
Feature importance indicates how strongly each feature influences predictions.

For tree-based models (Random Forest, Decision Tree, XGBoost):
- Scores reflect frequency and effectiveness of splits using the feature
- Higher scores indicate greater influence

Use cases:
1. Identify key predictors
2. Perform feature selection to simplify models
3. Diagnose data issues or unexpected signals

Note: Importance does not imply causality; top features may correlate with others.
"""

REGRESSION_METRICS_EXPLANATION = """
Key regression metrics:

1. Mean Squared Error (MSE): average squared difference between predictions and true values
   - Lower is better; perfect predictions yield MSE = 0
   - Units are the square of the target variable

2. Coefficient of Determination (R²): proportion of variance explained
   - Typically between 0 and 1; 1 means perfect fit
   - Can be negative, worse than predicting the mean

3. Residual Plot: shows differences (residuals) between predictions and true values
   - Ideally residuals are randomly distributed around 0
   - Helps detect non-linearity, heteroscedasticity, etc.

Use these together to assess model suitability and performance.
"""

SHAP_FEATURE_IMPORTANCE_EXPLANATION = """
The SHAP feature importance chart shows each feature's average absolute contribution to predictions.

- Each bar represents a feature
- Bar length is the mean absolute SHAP value (average impact on predictions)
- Features are ordered from most to least important

This helps identify which features drive predictions and informs feature engineering or model tuning.
For linear regression, SHAP values correspond to coefficients (considering scaling). Positive SHAP increases the prediction; negative decreases it.
"""

SHAP_DEPENDENCE_PLOT_EXPLANATION = """
The SHAP dependence plot shows how a chosen feature's value affects its SHAP value (impact on predictions).

- X-axis: feature value
- Y-axis: SHAP value
- Each point is a sample
- Color encodes feature value magnitude (red = higher, blue = lower)

Use it to observe:
1. Whether relationships are linear, monotonic, or complex
2. Ranges where the feature has positive or negative impact
3. Potential thresholds where predictions change sharply

For linear regression, the plot is often a straight line, with slope matching the coefficient.
"""

LINEAR_REGRESSION_FEATURE_IMPORTANCE_EXPLANATION = """
For linear regression, feature importance is derived from the absolute value of coefficients.
Larger absolute values imply greater influence on predictions.
Note that this ignores feature scaling; interpret in the context of feature meaning and scale.
"""

## Removed unused constant XGBOOST_LABEL_ENCODING_EXPLANATION
