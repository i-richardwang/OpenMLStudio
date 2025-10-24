import streamlit as st
import numpy as np


def display_info_message():
    st.info(
        "欢迎使用 OpenMLStudio！支持二分类（仅 2 个类别）和回归任务。"
        "上传数据、训练模型，并通过自动超参数调优生成预测。"
    )


def display_data_split_settings():
    with st.expander("数据划分设置", expanded=False):
        st.markdown("#### 训练/测试集划分")

    # Provide a switch to decide whether to split a test set
        st.session_state.split_test_set = st.checkbox(
            "创建测试集",
            value=st.session_state.get("split_test_set", True),
            help="取消勾选以使用全部数据训练（不单独划分测试集）",
        )

        if st.session_state.split_test_set:
            # Store current and confirmed test_size in session state
            if "current_test_size" not in st.session_state:
                st.session_state.current_test_size = 0.3
            if "confirmed_test_size" not in st.session_state:
                st.session_state.confirmed_test_size = 0.3

            # Slider to adjust test_size
            new_test_size = st.slider(
                "测试集比例",
                min_value=0.1,
                max_value=0.5,
                value=st.session_state.current_test_size,
                step=0.05,
                help="设置用于测试的数据比例（推荐：0.2–0.3）",
            )

            # Update current test_size
            st.session_state.current_test_size = new_test_size

            # Confirm button
            if st.button("确认数据划分设置"):
                st.session_state.confirmed_test_size = new_test_size
                st.success(f"数据划分已更新。测试集大小：{new_test_size:.2f}")
        else:
            st.info("使用全部数据训练（无测试集）。")

    # Ensure other parts use confirmed test_size
    st.session_state.test_size = (
        st.session_state.confirmed_test_size if st.session_state.split_test_set else 0.0
    )


def display_preprocessing_settings():
    with st.expander("预处理设置", expanded=False):
        st.markdown("#### 选择预处理方法")

        col1, col2 = st.columns(2)
        with col1:
            st.session_state.numeric_preprocessor = st.selectbox(
                "数值特征预处理",
                options=["StandardScaler", "passthrough"],
                index=(
                    0
                    if st.session_state.numeric_preprocessor == "StandardScaler"
                    else 1
                ),
                help="StandardScaler: 标准化数值特征\npassthrough: 不处理",
            )
        with col2:
            st.session_state.categorical_preprocessor = st.selectbox(
                "分类特征预处理",
                options=["OneHotEncoder", "OrdinalEncoder", "passthrough"],
                index=["OneHotEncoder", "OrdinalEncoder", "passthrough"].index(
                    st.session_state.categorical_preprocessor
                ),
                help="OneHotEncoder: 独热编码\nOrdinalEncoder: 序数编码\npassthrough: 不处理",
            )

        if st.button("确认预处理设置"):
            st.success(
                f"预处理已更新。数值：{st.session_state.numeric_preprocessor}，分类：{st.session_state.categorical_preprocessor}"
            )


def display_random_forest_settings():
    st.markdown("#### Random Forest 超参数")
    col1, col2 = st.columns(2)
    with col1:
        n_estimators_range = st.slider(
            "n_estimators range",
            min_value=10,
            max_value=500,
            value=st.session_state.rf_param_grid["n_estimators"],
            step=10,
        )
        max_depth_range = st.slider(
            "max_depth range",
            min_value=1,
            max_value=50,
            value=st.session_state.rf_param_grid["max_depth"],
        )
    with col2:
        min_samples_split_range = st.slider(
            "min_samples_split range",
            min_value=2,
            max_value=30,
            value=st.session_state.rf_param_grid["min_samples_split"],
        )
        min_samples_leaf_range = st.slider(
            "min_samples_leaf range",
            min_value=1,
            max_value=30,
            value=st.session_state.rf_param_grid["min_samples_leaf"],
        )

    max_features_options = st.multiselect(
        "max_features options",
        options=["sqrt", "log2"]
        + list(range(1, len(st.session_state.feature_columns) + 1)),
        default=st.session_state.rf_param_grid["max_features"],
    )

    st.session_state.rf_n_trials = st.slider(
        "优化迭代次数 (n_trials)",
        min_value=50,
        max_value=500,
        value=st.session_state.rf_n_trials,
        step=10,
        help="增加迭代次数可能提高性能，但会增加训练时间。",
    )

    if st.button("确认 Random Forest 设置"):
        st.session_state.rf_param_grid = {
            "n_estimators": n_estimators_range,
            "max_depth": max_depth_range,
            "min_samples_split": min_samples_split_range,
            "min_samples_leaf": min_samples_leaf_range,
            "max_features": max_features_options,
        }
        st.success("Random Forest 参数已更新。将在下次训练中使用。")

    if st.session_state.rf_n_trials > 300:
        st.warning("注意：大量迭代次数会显著增加训练时间。")


def display_decision_tree_settings():
    st.markdown("#### Decision Tree 超参数")

    def create_param_range(param_name, default_values):
        non_none_values = [v for v in default_values if v is not None]
        min_val, max_val = min(non_none_values), max(non_none_values)
        step = min(
            set(
                non_none_values[i + 1] - non_none_values[i]
                for i in range(len(non_none_values) - 1)
            ),
            default=1,
        )

        col1, col2, col3, col4 = st.columns([3, 3, 3, 2])
        with col1:
            start = st.number_input(f"{param_name} min", value=min_val, step=step)
        with col2:
            end = st.number_input(f"{param_name} max", value=max_val, step=step)
        with col3:
            custom_step = st.number_input(f"{param_name} step", value=step, min_value=step)
        with col4:
            include_none = st.checkbox("Include None", key=f"{param_name}_none", value=None in default_values)

        values = list(range(int(start), int(end) + int(custom_step), int(custom_step)))
        if include_none:
            values.append(None)

        return values

    default_params = st.session_state.dt_param_grid
    max_depth = create_param_range("max_depth", default_params["estimator__max_depth"])
    min_samples_split = create_param_range(
        "min_samples_split", default_params["estimator__min_samples_split"]
    )
    min_samples_leaf = create_param_range(
        "min_samples_leaf", default_params["estimator__min_samples_leaf"]
    )
    max_leaf_nodes = create_param_range(
        "max_leaf_nodes", default_params["estimator__max_leaf_nodes"]
    )

    if st.button("确认 Decision Tree 设置"):
        new_param_grid = {
            "estimator__max_depth": max_depth,
            "estimator__min_samples_split": min_samples_split,
            "estimator__min_samples_leaf": min_samples_leaf,
            "estimator__max_leaf_nodes": max_leaf_nodes,
        }

        # Compute parameter space size
        param_space_size = np.prod([len(v) for v in new_param_grid.values()])

        st.session_state.dt_param_grid = new_param_grid
        st.success(
            f"Decision Tree 参数已更新。将在下次训练中使用。参数空间大小：{param_space_size:,} 种组合。"
        )

        # Optional: warn if parameter space too large
        if param_space_size > 1000000:
            st.warning("警告：参数空间非常大，可能导致训练时间很长。建议减少范围或增加步长。")


def display_xgboost_settings():
    st.markdown("#### XGBoost 超参数")
    col1, col2 = st.columns(2)
    with col1:
        n_estimators_range = st.slider(
            "n_estimators range",
            min_value=50,
            max_value=1000,
            value=st.session_state.xgb_param_ranges["n_estimators"],
            step=50,
        )
        max_depth_range = st.slider(
            "max_depth range",
            min_value=1,
            max_value=15,
            value=st.session_state.xgb_param_ranges["max_depth"],
        )
        learning_rate_range = st.slider(
            "learning_rate range",
            min_value=0.01,
            max_value=1.0,
            value=st.session_state.xgb_param_ranges["learning_rate"],
            step=0.01,
        )
    with col2:
        subsample_range = st.slider(
            "subsample range",
            min_value=0.5,
            max_value=1.0,
            value=st.session_state.xgb_param_ranges["subsample"],
            step=0.1,
        )
        colsample_bytree_range = st.slider(
            "colsample_bytree range",
            min_value=0.5,
            max_value=1.0,
            value=st.session_state.xgb_param_ranges["colsample_bytree"],
            step=0.1,
        )
        min_child_weight_range = st.slider(
            "min_child_weight range",
            min_value=1,
            max_value=20,
            value=st.session_state.xgb_param_ranges["min_child_weight"],
        )

    st.session_state.xgb_n_trials = st.slider(
        "优化迭代次数 (n_trials)",
        min_value=100,
        max_value=2000,
        value=st.session_state.xgb_n_trials,
        step=50,
        help="增加迭代次数可能提高性能，但会增加训练时间。",
    )

    if st.button("确认 XGBoost 设置"):
        st.session_state.xgb_param_ranges = {
            "n_estimators": n_estimators_range,
            "max_depth": max_depth_range,
            "learning_rate": learning_rate_range,
            "subsample": subsample_range,
            "colsample_bytree": colsample_bytree_range,
            "min_child_weight": min_child_weight_range,
            "reg_alpha": st.session_state.xgb_param_ranges["reg_alpha"],
            "reg_lambda": st.session_state.xgb_param_ranges["reg_lambda"],
        }
        st.success("XGBoost 参数已更新。将在下次训练中使用。")

    if st.session_state.xgb_n_trials > 500:
        st.warning("注意：大量迭代次数会显著增加训练时间。")


def display_linear_regression_settings():
    st.markdown("#### Linear Regression 设置")

    st.info("Linear Regression 不需要额外的超参数。它会自动拟合最佳系数。")


def display_model_selection():
    st.markdown("## 模型选择")
    with st.container(border=True):
        model_options = ["Random Forest", "Decision Tree", "XGBoost", "Linear Regression"]

        if st.session_state.problem_type == "classification":
            model_options.remove("Linear Regression")

        st.session_state.model_type = st.radio(
            "选择模型类型",
            model_options,
            key="model_type_radio",
        )
