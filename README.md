# Titanic 生存預測 — RESTful API & Ajax + 機器學習

在原本的 `titanic_restful_project`（Flask + SQLite 的乘客資料 CRUD）基礎上，
使用 **RESTful API + Ajax** 串接 **scikit-learn** 機器學習，完成：

- 🧠 **一鍵模型訓練**：網頁上按一個按鈕，就自動切分資料、以 `GridSearchCV` 搜尋最佳超參數、評估並用 `joblib` 存檔。
- 📊 **顯示最佳超參數**：訓練完成後即時顯示最佳超參數、交叉驗證分數、混淆矩陣、特徵重要度。
- ✅ **訓練完成的視覺回饋**：訓練中顯示轉圈動畫，完成後以綠色卡片提示結果。
- 🔮 **生存預測（含機率）**：支援「單筆表單輸入」與「CSV 批次上傳」，輸出「是否生還」**與「生還機率」**。
- 📈 **資料分析視覺化 (EDA)**：性別、艙等、年齡層、家庭人數、登船港口、票價等面向的生還率視覺化。

---

## 一、目錄結構

```
titanic-survival-ml/
├── README.md
├── requirements.txt
├── models/                          # 訓練好的模型 (joblib) 集中存放於此
│   ├── titanic_model.joblib         #   模型本體 (Pipeline)
│   └── titanic_model_meta.joblib    #   超參數與評估指標等中繼資料
└── titanic_restful_project/
    ├── app.py                       # Flask 主程式：CRUD API + 機器學習 API
    ├── ml.py                        # 機器學習核心：訓練 / 預測 / EDA
    ├── init_db.py                   # 由 titanic.csv 建立 SQLite 資料庫
    ├── titanic.csv                  # Titanic 資料集
    └── templates/
        ├── index.html               # 乘客資料管理 (原有) + 導覽列
        ├── new.html / edit.html     # 新增 / 編輯乘客 (原有)
        ├── train.html               # 模型訓練頁 (新增)
        ├── predict.html             # 生存預測頁：單筆 + CSV (新增)
        └── eda.html                 # 資料分析視覺化頁 (新增)
```

> 依作業要求，訓練後的模型統一以 `joblib` 儲存於專案根目錄的 `models/`。

---

## 二、安裝步驟

需求：Python 3.10+（開發環境為 Python 3.12）。

```bash
# 1. 進入專案根目錄
cd titanic-survival-ml

# 2. (建議) 建立虛擬環境
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. 安裝套件
pip install -r requirements.txt
```

`requirements.txt`：

```
Flask==3.1.3
pandas==3.0.3
numpy==2.4.6
scikit-learn==1.9.0
joblib==1.5.3
```

---

## 三、執行步驟

```bash
# 1. 進入 Flask 專案資料夾
cd titanic_restful_project

# 2. 由 CSV 建立 SQLite 資料庫 (第一次執行必做)
python init_db.py

# 3. 啟動 Flask
python app.py
```

啟動後開啟瀏覽器：<http://127.0.0.1:5000>

操作流程（建議順序）：

1. **資料分析視覺化** (`/ml/eda`)：先觀察資料，了解哪些因素影響生還。
2. **模型訓練** (`/ml/train`)：選擇演算法 → 按「開始訓練」→ 查看最佳超參數與準確率。
3. **生存預測** (`/ml/predict`)：
   - 單筆：填寫乘客資料 → 按「預測」→ 看到「生還/未生還」與生還機率。
   - 批次：上傳 CSV（可直接用專案內的 `titanic.csv`）→ 表格顯示每列預測與機率 → 可下載結果 CSV。

---

## 四、功能與程式說明

### 1. 機器學習流程 (`ml.py`)

| 階段 | 說明 |
| --- | --- |
| 讀取資料 | 從 SQLite 的 `titanic` 表讀取全部資料 |
| 特徵工程 | 衍生 `FamilySize = SibSp + Parch + 1`、由 `Name` 擷取稱謂 `Title`（Mr/Mrs/Miss/Master/Rare） |
| 前處理 | 數值欄位補中位數 + 標準化；類別欄位補眾數 + One-Hot（皆封裝於 `ColumnTransformer`） |
| 模型 | `RandomForestClassifier` 或 `LogisticRegression`，與前處理一起放進 `Pipeline` |
| 調參 | `GridSearchCV`（5-fold 交叉驗證，以 accuracy 為評分）自動搜尋最佳超參數 |
| 評估 | 測試集準確率、Precision、Recall、F1、混淆矩陣、特徵重要度 |
| 儲存 | `joblib.dump()` 將整個 Pipeline 存到 `models/titanic_model.joblib` |

使用的特徵：`Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, FamilySize, Title`。
因為前處理與模型封裝在同一個 `Pipeline`，**預測時的資料處理與訓練時完全一致**，不會有欄位對不上的問題。

### 2. RESTful API 一覽

| 方法 | 路徑 | 說明 |
| --- | --- | --- |
| GET | `/api/passengers` | 乘客清單（分頁 + 姓名搜尋）*（原有）* |
| GET/POST/PUT/DELETE | `/api/passengers/<id>` | 乘客 CRUD *（原有）* |
| **GET** | **`/api/ml/model`** | 查詢目前模型狀態與中繼資料 |
| **POST** | **`/api/ml/train`** | 一鍵訓練（body：`{"model_name": "random_forest"}`） |
| **POST** | **`/api/ml/predict`** | 單筆預測，回傳 `prediction` 與 `survival_probability` |
| **POST** | **`/api/ml/predict_csv`** | CSV 批次預測（form-data：`file`） |
| **GET** | **`/api/ml/eda`** | 資料視覺化所需的彙總統計 |

範例：單筆預測

```bash
curl -X POST http://127.0.0.1:5000/api/ml/predict \
  -H "Content-Type: application/json" \
  -d '{"Name":"Cumings, Mrs. John","Pclass":1,"Sex":"female","Age":38,"SibSp":1,"Parch":0,"Fare":71.28,"Embarked":"C"}'
# => {"result":{"prediction":1,"survived":true,"survival_probability":0.9995}, ...}
```

### 3. 前端（Ajax）

所有頁面皆以原生 `fetch()` 呼叫上述 API，不需重新整理頁面：

- `train.html`：按鈕觸發訓練，訓練中顯示 spinner，完成後渲染指標卡、超參數表、混淆矩陣與特徵重要度長條圖。
- `predict.html`：單筆結果以綠/紅卡片 + 機率量表呈現；CSV 結果以表格列出每列預測並可下載。
- `eda.html`：以純 CSS/SVG 長條圖呈現各面向生還率（顏色由紅到綠對應生還率高低），**無外部 CDN 依賴，可離線展示**。

---

## 五、實測結果（參考）

以隨機森林（`GridSearchCV` 調參）在 20% 測試集上的表現：

- 最佳超參數：`max_depth=8, min_samples_split=5, n_estimators=300`
- 測試集準確率：約 **81.6%**、5-fold 交叉驗證準確率：約 **82.6%**
- 最重要特徵：`Fare`、`Sex`、`Title`、`Age`
- EDA 驗證：女性生還率 **74.2%** vs 男性 **18.9%**；頭等艙 vs 三等艙生還率差距明顯。

> 每次重新訓練的數字會因隨機切分略有差異，屬正常現象。
