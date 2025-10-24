# OpenMLStudio

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.48+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Version](https://img.shields.io/badge/Version-1.0.0-orange.svg)

[English](README.md) | 简体中文

一款开源的机器学习平台，基于 Streamlit 构建，专注于二分类和回归任务。支持数据上传、模型训练、性能评估、SHAP 模型解释和预测功能。

项目地址：[i-richardwang/OpenMLStudio](https://github.com/i-richardwang/OpenMLStudio)

## 🏗️ 系统架构

```mermaid
graph TB
    UI[🌐 Streamlit Web UI]
    UserData[(📊 用户数据<br/>CSV/Excel)]

    subgraph Core[🧠 核心引擎]
        Train[训练模块]
        Predict[预测模块]
    end

    subgraph Algorithms[🤖 算法库]
        RF[随机森林]
        DT[决策树]
        XGB[XGBoost]
        LR[线性回归]
    end

    subgraph Analysis[📊 分析工具]
        SHAP[SHAP 解释]
        VIZ[性能可视化]
        Eval[模型评估]
    end

    subgraph Storage[💾 存储层]
        Models[(训练好的模型)]
        Results[(预测结果)]
    end

    subgraph Stack[🔧 技术栈]
        SKL[scikit-learn]
        XGBLib[XGBoost]
        SHAPLib[SHAP]
        Plotly[Plotly]
        Optuna[Optuna]
    end

    %% 数据流
    UI --> Train
    UI --> Predict
    UserData --> Train
    UserData --> Predict

    Train --> Algorithms
    Train --> Analysis
    Train --> Models

    Predict --> Models
    Predict --> Results

    %% 算法与技术栈对应
    RF --> SKL
    DT --> SKL
    XGB --> XGBLib
    LR --> SKL

    RF --> Optuna
    XGB --> Optuna

    SHAP --> SHAPLib
    VIZ --> Plotly
    Eval --> SKL

    %% 样式
    classDef coreStyle fill:#f3e5f5,stroke:#7b1fa2,stroke-width:3px
    classDef algoStyle fill:#e8f5e8,stroke:#388e3c,stroke-width:2px
    classDef analysisStyle fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    classDef storageStyle fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    classDef stackStyle fill:#f5f5f5,stroke:#616161,stroke-width:2px
    classDef dataStyle fill:#e1f5fe,stroke:#01579b,stroke-width:2px

    class Train,Predict coreStyle
    class RF,DT,XGB,LR algoStyle
    class SHAP,VIZ,Eval analysisStyle
    class Models,Results storageStyle
    class SKL,XGBLib,SHAPLib,Plotly,Optuna stackStyle
    class UserData dataStyle
```

### 架构说明

- **🧠 核心引擎**: 包含训练和预测的主要逻辑
- **🤖 算法库**: 支持随机森林、决策树、XGBoost、线性回归
- **📊 分析工具**: SHAP 模型解释、性能可视化、模型评估
- **💾 存储层**: 持久化保存模型和预测结果
- **🔧 技术栈**: scikit-learn、XGBoost、SHAP、Plotly、Optuna（用于 RF/XGB 超参数优化）
- **📊 用户数据**: 支持 CSV/Excel 格式

### 📁 核心模块

```
OpenMLStudio/
├── backend/analysis/         # 🧠 核心机器学习逻辑
│   ├── model_utils.py        # 基础工具
│   ├── model_training.py     # 训练引擎
│   ├── model_prediction.py   # 预测引擎
│   ├── shap_analysis.py      # SHAP 模型解释
│   ├── visualization.py      # 性能可视化
│   ├── random_forest_trainer.py       # 随机森林
│   ├── decision_tree_trainer.py       # 决策树
│   ├── xgboost_trainer.py             # XGBoost
│   └── linear_regression_trainer.py   # 线性回归
├── frontend/                 # 🌐 Web 界面
├── data/ml_models/          # 💾 模型存储
├── pyproject.toml           # 🔧 依赖和配置
└── uv.lock                  # 🔒 依赖锁定文件
```

## ✨ 核心功能

- 二分类（仅支持 2 个类别）和回归任务
- 随机森林、决策树、XGBoost、线性回归算法
- 自动超参数调优（Optuna、GridSearchCV）
- SHAP 模型可解释性分析
- 模型保存与加载
- CSV/Excel 数据上传

## 🚀 快速开始

```bash
# 安装依赖
uv sync

# 启动应用
uv run streamlit run frontend/app.py

# 在浏览器中访问 http://localhost:8501
```

## 📋 使用流程

```mermaid
flowchart TD
    A[🚀 启动 OpenMLStudio] --> B{选择模式}

    B -->|训练新模型| C[📊 上传数据]
    B -->|使用已有模型| M[📁 选择已保存的模型]

    C --> D[🔍 数据预览与验证]
    D --> E[⚙️ 选择特征与目标变量]
    E --> F[🤖 选择算法]
    F --> G[🔧 配置参数]
    G --> H{启用自动调参？}

    H -->|是| I[🎯 超参数优化]
    H -->|否| J[📈 开始训练]
    I --> J

    J --> K[📊 性能评估]
    K --> L[🔍 SHAP 模型解释]
    L --> N[💾 保存训练好的模型]

    M --> O[📤 上传待预测数据]
    O --> P[✅ 数据验证]
    P --> Q[🔮 执行预测]
    Q --> R[📈 可视化预测结果]
    R --> S[📥 下载预测结果]

    N --> T[🎉 完成]
    S --> T

    classDef startEnd fill:#4CAF50,stroke:#2E7D32,stroke-width:3px,color:#fff
    classDef process fill:#2196F3,stroke:#1565C0,stroke-width:2px,color:#fff
    classDef decision fill:#FF9800,stroke:#E65100,stroke-width:2px,color:#fff
    classDef data fill:#9C27B0,stroke:#6A1B9A,stroke-width:2px,color:#fff
    classDef analysis fill:#F44336,stroke:#C62828,stroke-width:2px,color:#fff

    class A,T startEnd
    class C,D,E,F,G,I,J,K,L,N,O,P,Q,R,S process
    class B,H decision
    class M data
    class L analysis
```

## 📖 使用指南

### 训练模式
1. 上传 CSV 或 Excel 文件
2. 选择目标变量（分类任务需要恰好 2 个类别）和特征列
3. 选择算法并调整参数
4. 训练模型并查看性能指标
5. 保存训练好的模型

### 预测模式
1. 选择已保存的模型
2. 上传新数据
3. 生成预测结果并下载

**重要提示**: 分类任务仅支持二分类（恰好 2 个类别），不支持多分类任务。

## 🛠️ 技术栈

- Streamlit（Web 界面）
- scikit-learn、XGBoost（机器学习）
- SHAP（模型可解释性）
- Plotly（交互式可视化）
- Optuna（超参数优化）

## 📄 开源协议

本项目采用 MIT 协议开源。详见 [LICENSE](LICENSE) 文件。

