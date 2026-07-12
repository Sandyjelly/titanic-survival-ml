"""
ml.py
================================================================
Titanic 生存預測的機器學習核心模組。

這個檔案把「訓練」與「預測」的邏輯從 Flask 的路由中抽離出來，
讓 app.py 專心處理 HTTP / API，ml.py 專心處理機器學習。

主要功能：
1. 從 SQLite 讀取資料 -> 特徵工程 -> 建立 sklearn Pipeline
2. 使用 GridSearchCV 自動調整超參數 (hyperparameter tuning)
3. 回報最佳超參數、交叉驗證分數、測試集分數、混淆矩陣、特徵重要度
4. 使用 joblib 儲存 / 載入模型 (存到專案根目錄的 ../models/)
5. 對「單筆輸入」或「CSV 批次」進行預測，並輸出「生還機率」
6. 提供資料視覺化 (EDA) 所需的彙總統計
================================================================
"""

import os
import time
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# 路徑設定
# ============================================================

# 這個檔案所在的資料夾 (…/titanic_restful_project)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 專案根目錄 (…/) 底下的 models 資料夾，依作業要求把模型集中放這裡
MODELS_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "models"))

# 訓練好的模型與其中繼資料 (metadata) 檔案
MODEL_PATH = os.path.join(MODELS_DIR, "titanic_model.joblib")
META_PATH = os.path.join(MODELS_DIR, "titanic_model_meta.joblib")

# SQLite 資料庫路徑 (與 app.py 使用同一個 my_db.db)
DB_PATH = os.path.join(BASE_DIR, "my_db.db")

# 確保 models 資料夾存在
os.makedirs(MODELS_DIR, exist_ok=True)


# ============================================================
# 特徵設定
# ============================================================

# 我們用來預測的特徵欄位
NUMERIC_FEATURES = ["Age", "SibSp", "Parch", "Fare", "FamilySize"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked", "Title"]
TARGET = "Survived"

# 前端單筆預測會用到的原始輸入欄位 (FamilySize、Title 由後端自動衍生)
RAW_INPUT_FIELDS = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Name",
]


# ============================================================
# 特徵工程
# ============================================================

def _extract_title(name):
    """從姓名中擷取稱謂 (Mr, Mrs, Miss, Master…)，並歸類成常見的幾類。"""
    if not isinstance(name, str) or "." not in name:
        return "Rare"
    # 例如 "Braund, Mr. Owen Harris" -> "Mr"
    try:
        title = name.split(",")[1].split(".")[0].strip()
    except IndexError:
        return "Rare"

    mapping = {
        "Mr": "Mr",
        "Mrs": "Mrs",
        "Miss": "Miss",
        "Master": "Master",
        "Ms": "Miss",
        "Mlle": "Miss",
        "Mme": "Mrs",
    }
    return mapping.get(title, "Rare")


def engineer_features(df):
    """
    對 DataFrame 進行特徵工程，回傳只包含模型需要欄位的新 DataFrame。
    - FamilySize = SibSp + Parch + 1
    - Title      = 從 Name 擷取的稱謂
    此函式同時用於「訓練」與「預測」，確保兩邊的特徵處理完全一致。
    """
    df = df.copy()

    # 家庭人數 (含自己)
    df["SibSp"] = pd.to_numeric(df.get("SibSp"), errors="coerce").fillna(0)
    df["Parch"] = pd.to_numeric(df.get("Parch"), errors="coerce").fillna(0)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # 稱謂
    if "Name" in df.columns:
        df["Title"] = df["Name"].apply(_extract_title)
    else:
        df["Title"] = "Rare"

    # Pclass 當作類別 (字串)，讓 OneHotEncoder 處理
    df["Pclass"] = df["Pclass"].astype(str)

    # Embarked 缺值先補一個字串，交給後續的 imputer / encoder
    if "Embarked" in df.columns:
        df["Embarked"] = df["Embarked"].replace("", np.nan)

    # 數值欄位轉型
    for col in ["Age", "Fare"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    keep = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    keep = [c for c in keep if c in df.columns]
    return df[keep]


# ============================================================
# 讀取訓練資料
# ============================================================

def load_training_dataframe():
    """從 SQLite 的 titanic 資料表讀取完整資料，回傳 pandas DataFrame。"""
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            "找不到資料庫 my_db.db，請先執行 `python init_db.py` 建立資料庫。"
        )
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query("SELECT * FROM titanic", conn)
    finally:
        conn.close()
    return df


# ============================================================
# 建立 Pipeline 與超參數搜尋空間
# ============================================================

def _build_preprocessor():
    """建立資料前處理器：數值補中位數 + 標準化；類別補眾數 + One-Hot。"""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def _build_model_and_grid(model_name):
    """
    根據使用者選擇的模型名稱，回傳 (分類器, 超參數搜尋空間)。
    支援 random_forest 與 logistic_regression。
    """
    if model_name == "logistic_regression":
        clf = LogisticRegression(max_iter=1000)
        grid = {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs", "liblinear"],
        }
    else:  # 預設 random_forest
        model_name = "random_forest"
        clf = RandomForestClassifier(random_state=42)
        grid = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [4, 6, 8, None],
            "model__min_samples_split": [2, 5],
        }
    return model_name, clf, grid


# ============================================================
# 訓練 (含超參數調整)
# ============================================================

def train_model(model_name="random_forest", test_size=0.2, cv=5):
    """
    一鍵訓練：讀資料 -> 特徵工程 -> GridSearchCV 調參 -> 評估 -> 存檔。
    回傳一個可直接 jsonify 的 dict，包含最佳超參數與各項評估指標。
    """
    start = time.time()

    # 1. 讀資料
    raw = load_training_dataframe()
    if TARGET not in raw.columns:
        raise ValueError("資料表缺少 Survived 欄位，無法訓練。")

    y = pd.to_numeric(raw[TARGET], errors="coerce")
    X = engineer_features(raw)

    # 丟掉目標值缺失的資料列
    valid = y.notna()
    X, y = X[valid], y[valid].astype(int)

    # 2. 切分訓練 / 測試
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # 3. 建立完整 Pipeline (前處理 + 模型)
    resolved_name, clf, grid = _build_model_and_grid(model_name)
    pipeline = Pipeline(steps=[
        ("preprocessor", _build_preprocessor()),
        ("model", clf),
    ])

    # 4. GridSearchCV 自動調參 (以 accuracy 為評分標準)
    search = GridSearchCV(
        pipeline,
        param_grid=grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    # 5. 在測試集上評估
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred).tolist()
    metrics = {
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "cv_best_accuracy": round(float(search.best_score_), 4),
    }

    # 6. 特徵重要度 (只有樹模型有 feature_importances_)
    feature_importances = _get_feature_importances(best_model)

    # 7. 整理最佳超參數 (去掉 model__ 前綴，比較好讀)
    best_params = {
        k.replace("model__", ""): v for k, v in search.best_params_.items()
    }

    elapsed = round(time.time() - start, 2)

    meta = {
        "model_name": resolved_name,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_params": best_params,
        "metrics": metrics,
        "confusion_matrix": cm,
        "feature_importances": feature_importances,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv": cv,
        "elapsed_seconds": elapsed,
    }

    # 8. 用 joblib 存檔 (模型 + 中繼資料)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(meta, META_PATH)

    return meta


def _get_feature_importances(fitted_pipeline):
    """從已訓練好的 Pipeline 取出特徵重要度，對齊 One-Hot 之後的欄位名稱。"""
    model = fitted_pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return []

    pre = fitted_pipeline.named_steps["preprocessor"]
    try:
        names = pre.get_feature_names_out()
    except Exception:
        names = [f"f{i}" for i in range(len(model.feature_importances_))]

    pairs = sorted(
        zip(names, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    # 只回傳前 12 名，並清掉冗長的前綴讓前端好讀
    result = []
    for name, imp in pairs[:12]:
        clean = name.replace("num__", "").replace("cat__", "")
        result.append({"feature": clean, "importance": round(float(imp), 4)})
    return result


# ============================================================
# 載入模型 / 查詢狀態
# ============================================================

def model_exists():
    return os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)


def load_model():
    if not model_exists():
        raise FileNotFoundError("尚未訓練模型，請先到訓練頁面按下「開始訓練」。")
    return joblib.load(MODEL_PATH)


def load_meta():
    if not os.path.exists(META_PATH):
        return None
    return joblib.load(META_PATH)


# ============================================================
# 預測
# ============================================================

def predict_records(records):
    """
    對一批 dict (每個 dict 是一位乘客) 進行預測。
    回傳 list，每個元素包含 prediction (0/1)、survived (bool)、
    probability (生還機率, 0~1)。
    """
    model = load_model()

    df = pd.DataFrame(records)
    X = engineer_features(df)

    preds = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    results = []
    for i in range(len(df)):
        p = int(preds[i])
        results.append({
            "prediction": p,
            "survived": bool(p == 1),
            "survival_probability": round(float(proba[i]), 4),
        })
    return results


def predict_single(record):
    """單筆預測，回傳單一結果 dict。"""
    return predict_records([record])[0]


def predict_csv(file_stream):
    """
    對上傳的 CSV 檔進行批次預測。
    回傳 (results, columns)：
      - results: 原始每列資料 + 預測結果 的 list[dict]
      - 會保留原本的 Name / PassengerId 等欄位方便對照
    """
    df = pd.read_csv(file_stream)
    original = df.copy()

    preds = predict_records(df.to_dict(orient="records"))

    rows = []
    for i, row in original.iterrows():
        item = row.where(pd.notnull(row), None).to_dict()
        item["prediction"] = preds[i]["prediction"]
        item["survived"] = preds[i]["survived"]
        item["survival_probability"] = preds[i]["survival_probability"]
        rows.append(item)
    return rows


# ============================================================
# 資料視覺化 (EDA) 彙總
# ============================================================

def get_eda_summary():
    """
    計算資料分析視覺化所需的彙總統計，回傳一個可 jsonify 的 dict。
    涵蓋：整體生還率、性別、艙等、年齡層、家庭人數、登船港口、票價。
    """
    df = load_training_dataframe()
    df["Survived"] = pd.to_numeric(df["Survived"], errors="coerce")
    df = df[df["Survived"].notna()]
    total = int(len(df))

    def rate_by(col, order=None):
        """依某欄位分組計算 (人數, 生還率%)。"""
        g = df.groupby(col)["Survived"].agg(["count", "mean"])
        if order is not None:
            g = g.reindex(order).dropna(how="all")
        items = []
        for idx, r in g.iterrows():
            if pd.isna(r["count"]):
                continue
            items.append({
                "label": str(idx),
                "count": int(r["count"]),
                "survival_rate": round(float(r["mean"]) * 100, 1),
            })
        return items

    # 年齡分層
    df_age = df.dropna(subset=["Age"]).copy()
    df_age["Age"] = pd.to_numeric(df_age["Age"], errors="coerce")
    bins = [0, 12, 18, 30, 45, 60, 200]
    labels = ["0-12 兒童", "13-18 青少年", "19-30 青年",
              "31-45 壯年", "46-60 中年", "60+ 老年"]
    df_age["AgeGroup"] = pd.cut(df_age["Age"], bins=bins, labels=labels, right=True)
    age_items = []
    ag = df_age.groupby("AgeGroup", observed=True)["Survived"].agg(["count", "mean"])
    for idx, r in ag.iterrows():
        age_items.append({
            "label": str(idx),
            "count": int(r["count"]),
            "survival_rate": round(float(r["mean"]) * 100, 1),
        })

    # 家庭人數
    df_fam = df.copy()
    df_fam["FamilySize"] = (
        pd.to_numeric(df_fam["SibSp"], errors="coerce").fillna(0)
        + pd.to_numeric(df_fam["Parch"], errors="coerce").fillna(0)
        + 1
    ).astype(int)
    fam_items = rate_by_helper(df_fam, "FamilySize")

    # 票價分層
    df_fare = df.copy()
    df_fare["Fare"] = pd.to_numeric(df_fare["Fare"], errors="coerce")
    df_fare = df_fare.dropna(subset=["Fare"])
    fbins = [-0.01, 10, 30, 100, 1000]
    flabels = ["0-10", "10-30", "30-100", "100+"]
    df_fare["FareGroup"] = pd.cut(df_fare["Fare"], bins=fbins, labels=flabels)
    fare_items = []
    fg = df_fare.groupby("FareGroup", observed=True)["Survived"].agg(["count", "mean"])
    for idx, r in fg.iterrows():
        fare_items.append({
            "label": str(idx),
            "count": int(r["count"]),
            "survival_rate": round(float(r["mean"]) * 100, 1),
        })

    survived_count = int(df["Survived"].sum())
    return {
        "total": total,
        "survived": survived_count,
        "died": total - survived_count,
        "overall_survival_rate": round(survived_count / total * 100, 1) if total else 0,
        "by_sex": rate_by("Sex"),
        "by_pclass": rate_by("Pclass", order=[1, 2, 3]),
        "by_embarked": rate_by("Embarked", order=["C", "Q", "S"]),
        "by_age_group": age_items,
        "by_family_size": fam_items,
        "by_fare_group": fare_items,
    }


def rate_by_helper(df, col):
    """依欄位分組計算人數與生還率 (供家庭人數等使用)。"""
    g = df.groupby(col)["Survived"].agg(["count", "mean"]).sort_index()
    items = []
    for idx, r in g.iterrows():
        items.append({
            "label": str(idx),
            "count": int(r["count"]),
            "survival_rate": round(float(r["mean"]) * 100, 1),
        })
    return items
