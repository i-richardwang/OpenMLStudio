import streamlit as st
import pandas as pd
import numpy as np
from typing import List, Tuple

from backend.analysis.model_predictor import (
    ModelPredictor,
    list_available_models,
)
from backend.analysis.visualization import (
    create_prediction_distribution_plot,
)


def display_saved_model_selection() -> None:
    """Display the selection UI for saved models"""
    st.markdown("## 选择已保存的模型")
    with st.container(border=True):
        problem_type = (
            "classification"
            if st.session_state.problem_type == "classification"
            else "regression"
        )
        available_models = list_available_models(problem_type=problem_type)

        # Friendly message when no models are available
        if not available_models:
            st.info(
                "未找到可用的模型。请先在训练模式下训练并保存模型。"
            )
            return

        selected_model = st.selectbox("选择模型", available_models)

        if selected_model:
            try:
                load_and_display_model_info(selected_model, problem_type)
            except Exception as e:
                handle_model_loading_error(e, selected_model, problem_type)


def load_and_display_model_info(selected_model: str, problem_type: str) -> None:
    """
    Load and display model information.

    Args:
        selected_model: selected model name
        problem_type: problem type (classification or regression)
    """
    st.session_state.predictor.load_model(selected_model, problem_type)
    st.success(f"已加载模型：{selected_model}")

    model_info = st.session_state.predictor.get_model_info()
    display_model_metrics(model_info, problem_type)
    display_feature_list(model_info)
    display_model_performance(model_info, problem_type)

    st.info(
        f"当前模型类型：{'分类' if problem_type == 'classification' else '回归'}。"
    )


def display_model_metrics(model_info: dict, problem_type: str) -> None:
    """
    Display model metrics.

    Args:
        model_info: model information dictionary
        problem_type: problem type (classification or regression)
    """
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("模型类型", model_info["type"])
    with col2:
        st.metric("问题类型", "分类" if problem_type == "classification" else "回归")
    with col3:
        st.metric("所需特征数", len(model_info["features"]))


def display_feature_list(model_info: dict) -> None:
    """
    Show model feature list.

    Args:
        model_info: model information dictionary
    """
    with st.expander("查看所需特征"):
        features_df = pd.DataFrame(model_info["features"], columns=["特征名称"])
        st.dataframe(features_df, use_container_width=True)


def display_model_performance(model_info: dict, problem_type: str) -> None:
    """
    Show model performance.

    Args:
        model_info: model information dictionary
        problem_type: problem type (classification or regression)
    """
    if "performance" in model_info:
        st.markdown("### 模型性能")
        performance = model_info["performance"]
        if problem_type == "classification":
            st.metric("测试 ROC AUC", f"{performance['test_roc_auc']:.4f}")
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("测试 MSE", f"{performance['test_mse']:.4f}")
            with col2:
                if "test_r2" in performance:
                    st.metric("测试 R²", f"{performance['test_r2']:.4f}")


def handle_model_loading_error(
    error: Exception, selected_model: str, problem_type: str
) -> None:
    """
    Handle errors when loading models.

    Args:
        error: exception object
        selected_model: selected model name
        problem_type: problem type (classification or regression)
    """
    st.error(f"加载模型时出错：{str(error)}")
    st.error(f"错误类型：{type(error).__name__}")
    st.error(f"模型文件：{selected_model}")
    st.error(f"问题类型：{problem_type}")
    st.warning(
        "这可能是由于与当前版本不兼容或文件损坏。请尝试重新训练模型。"
    )


def display_prediction_execution() -> None:
    """Display prediction execution UI"""
    if st.session_state.data_validated:
        st.markdown("## 执行预测")
        with st.container(border=True):
            if st.button("运行预测", type="primary"):
                execute_prediction()


def execute_prediction() -> None:
    """Execute prediction"""
    with st.spinner("正在执行预测..."):
        try:
            predictions = st.session_state.predictor.predict(
                st.session_state.uploaded_data
            )
            st.session_state.predictions = predictions
            if st.session_state.predictor.problem_type == "classification":
                probabilities = st.session_state.predictor.predict_proba(
                    st.session_state.uploaded_data
                )
                st.session_state.probabilities = probabilities
            st.success("✅ 预测完成！")
        except Exception as e:
            st.error(f"预测过程中出错：{str(e)}")


def display_prediction_results() -> None:
    """Display prediction results"""
    if st.session_state.predictions is not None:
        st.markdown("## 预测结果")

        with st.container(border=True):
            display_prediction_distribution()
            display_prediction_preview()
            provide_download_option()


def display_prediction_distribution() -> None:
    """Display prediction distribution plot"""
    st.markdown("### 预测分布")
    fig = create_prediction_distribution_plot(
        st.session_state.predictions, st.session_state.predictor.problem_type
    )
    st.plotly_chart(fig, use_container_width=True)


def display_prediction_preview() -> None:
    """Display prediction preview"""
    st.markdown("### 预测预览")
    original_data = st.session_state.uploaded_data.copy()
    if st.session_state.predictor.problem_type == "classification":
        original_data["预测类别"] = st.session_state.predictions
        original_data["预测概率"] = st.session_state.probabilities[:, 1]
    else:
        original_data["预测值"] = st.session_state.predictions

    st.dataframe(original_data, use_container_width=True)


def provide_download_option() -> None:
    """Provide a download option for prediction results"""
    original_data = st.session_state.uploaded_data.copy()
    if st.session_state.predictor.problem_type == "classification":
        original_data["预测类别"] = st.session_state.predictions
        original_data["预测概率"] = st.session_state.probabilities[:, 1]
    else:
        original_data["预测值"] = st.session_state.predictions

    csv = original_data.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 下载预测结果",
        data=csv,
        file_name="prediction_results.csv",
        mime="text/csv",
    )
