import streamlit as st
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)

from frontend.ui_components import show_sidebar, show_footer, apply_common_styles
from pathlib import Path

# Apply custom styles
apply_common_styles()

# Render sidebar
show_sidebar()


def main():
    st.title("🚀 OpenMLStudio")
    st.markdown("---")
    st.markdown("### 开源机器学习平台")

    display_project_intro()
    display_architecture_diagrams()
    display_feature_overview()
    display_project_highlights()

    # Footer
    show_footer()


def display_project_intro():
    st.info(
        "OpenMLStudio 是一款开源机器学习平台，专注于二分类（2个类别）和回归任务。"
        "无需编码即可训练、评估和解释模型。"
    )


def display_feature_overview():
    st.markdown("## 功能特性")

    features = [
        ("📊 数据导入", "支持 CSV/Excel 上传与验证"),
        ("🤖 算法支持", "Random Forest、Decision Tree、XGBoost、Linear Regression"),
        ("⚙️ 自动调参", "Optuna 和 GridSearchCV 超参数优化"),
        ("📈 模型评估", "ROC-AUC、混淆矩阵、MSE、R²"),
        ("🔍 模型解释", "SHAP 可解释性分析"),
        ("💾 模型管理", "保存和复用训练好的模型"),
    ]

    cols = st.columns(2)
    for i, (icon, desc) in enumerate(features):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"##### {icon}")
                st.markdown(desc)


def display_project_highlights():
    st.markdown("## 核心亮点")
    st.markdown(
        """
        - 零编码 - 直观的 Web 界面操作
        - 支持二分类（2个类别）和回归任务
        - 自动超参数调优（Optuna、GridSearchCV）
        - SHAP 模型可解释性分析
        - 保存和复用训练好的模型
        """
    )


def display_architecture_diagrams():
    st.markdown("## 系统架构")
    assets_dir = Path(__file__).resolve().parent / "assets"

    diagrams = [
        ("系统架构图", assets_dir / "system_architecture.svg"),
        ("使用流程图", assets_dir / "usage_flow.svg"),
    ]

    for title, svg_path in diagrams:
        with st.expander(title, expanded=False):
            if svg_path.exists():
                st.image(str(svg_path), use_container_width=True)
            else:
                st.info("未找到架构图。请运行 'uv run render-diagrams --format svg' 生成。")


main()
