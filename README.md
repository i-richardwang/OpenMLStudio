# OpenMLStudio

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.48+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Version](https://img.shields.io/badge/Version-1.0.0-orange.svg)

English | [简体中文](README_zh.md)

An open-source Streamlit-based ML studio for binary classification (2 classes) and regression.
Supports data upload, model training, evaluation, SHAP interpretation, and prediction.

Repository: [i-richardwang/OpenMLStudio](https://github.com/i-richardwang/OpenMLStudio)

## 🏗️ System Architecture

```mermaid
graph TB
    UI[🌐 Streamlit Web UI]
    UserData[(📊 User Data<br/>CSV/Excel)]

    subgraph Core[🧠 Core Engine]
        Train[Training]
        Predict[Prediction]
    end

    subgraph Algorithms[🤖 Algorithms]
        RF[Random Forest]
        DT[Decision Tree]
        XGB[XGBoost]
        LR[Linear Regression]
    end

    subgraph Analysis[📊 Analysis]
        SHAP[SHAP]
        VIZ[Performance Viz]
        Eval[Evaluation]
    end

    subgraph Storage[💾 Storage]
        Models[(Trained Models)]
        Results[(Prediction Results)]
    end

    subgraph Stack[🔧 ML Stack]
        SKL[scikit-learn]
        XGBLib[XGBoost]
        SHAPLib[SHAP]
        Plotly[Plotly]
        Optuna[Optuna]
    end

    %% Data flow
    UI --> Train
    UI --> Predict
    UserData --> Train
    UserData --> Predict

    Train --> Algorithms
    Train --> Analysis
    Train --> Models

    Predict --> Models
    Predict --> Results

    %% Algorithm ↔ stack
    RF --> SKL
    DT --> SKL
    XGB --> XGBLib
    LR --> SKL

    RF --> Optuna
    XGB --> Optuna

    SHAP --> SHAPLib
    VIZ --> Plotly
    Eval --> SKL

    %% Styles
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

### Architecture Notes

- **🧠 Core Engine**: training and prediction logic
- **🤖 Algorithms**: Random Forest, Decision Tree, XGBoost, Linear Regression
- **📊 Analysis**: SHAP explanations, performance visualization, evaluation
- **💾 Storage**: persistence for models and prediction results
- **🔧 ML Stack**: scikit-learn, XGBoost, SHAP, Plotly, Optuna (RF/XGB)
- **📊 User Data**: CSV/Excel input supported

### 📁 Core Modules

```
OpenMLStudio/
├── backend/analysis/         # 🧠 Core ML logic
│   ├── model_utils.py        # Core utilities
│   ├── model_training.py     # Training engine
│   ├── model_prediction.py   # Prediction engine
│   ├── shap_analysis.py      # SHAP explanations
│   ├── visualization.py      # Performance visuals
│   ├── random_forest_trainer.py       # Random Forest
│   ├── decision_tree_trainer.py       # Decision Tree
│   ├── xgboost_trainer.py             # XGBoost
│   └── linear_regression_trainer.py   # Linear Regression
├── frontend/                 # 🌐 Web UI
├── data/ml_models/          # 💾 Model storage
├── pyproject.toml           # 🔧 Dependencies & config
└── uv.lock                  # 🔒 Dependency lock file
```

## Features

- Binary classification (2 classes) and regression
- Random Forest, Decision Tree, XGBoost, Linear Regression
- Auto hyperparameter tuning (Optuna, GridSearchCV)
- SHAP interpretability
- Model save/load
- CSV/Excel upload

## Quick Start

```bash
# Install dependencies
uv sync

# Run the app
uv run streamlit run frontend/app.py

# Open http://localhost:8501
```

## 📋 Usage Flow

```mermaid
flowchart TD
    A[🚀 Launch OpenMLStudio] --> B{Choose Mode}

    B -->|Train new model| C[📊 Upload Data]
    B -->|Use existing| M[📁 Select Saved Model]

    C --> D[🔍 Preview & Validate]
    D --> E[⚙️ Select Features & Target]
    E --> F[🤖 Choose Algorithm]
    F --> G[🔧 Configure Parameters]
    G --> H{Enable Auto-Tuning?}

    H -->|Yes| I[🎯 Hyperparameter Tuning]
    H -->|No| J[📈 Start Training]
    I --> J

    J --> K[📊 Performance Evaluation]
    K --> L[🔍 SHAP Explanations]
    L --> N[💾 Save Trained Model]

    M --> O[📤 Upload Data for Prediction]
    O --> P[✅ Validate Data]
    P --> Q[🔮 Run Prediction]
    Q --> R[📈 Visualize Predictions]
    R --> S[📥 Download Results]

    N --> T[🎉 Done]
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

## Usage

### Training Mode
1. Upload CSV/Excel
2. Select target (2 classes for classification) and features
3. Choose algorithm and tune parameters
4. Train and review performance
5. Save model

### Prediction Mode
1. Select saved model
2. Upload new data
3. Generate and download predictions

**Note**: Classification requires exactly 2 classes. Multi-class not supported.

## Tech Stack

- Streamlit (Web UI)
- scikit-learn, XGBoost (ML)
- SHAP (Explainability)
- Plotly (Visualization)
- Optuna (Tuning)

## License

This project is MIT-licensed. See [LICENSE](LICENSE).