# Olist 客戶分析 — 端到端資料分析專案

> 在巴西電商 Olist 的多表交易資料上，用 **SQL 建關聯式資料庫 → RFM / K-means 分群 → cohort 留存 → 複購傾向建模**，端到端回答「客戶是誰、誰會回來」，並說明模型的適用範圍。

### ▶ 線上互動儀表板：<https://raymond-chen-das.github.io/olist-customer-analysis/>

[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-online-C1432B?style=for-the-badge&logo=githubpages&logoColor=white)](https://raymond-chen-das.github.io/olist-customer-analysis/)
&nbsp;
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-relational%20DB-003B57?logo=sqlite&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-GBDT-EB0F00)
![Plotly](https://img.shields.io/badge/Plotly-viz-3F4F75?logo=plotly&logoColor=white)

---

### 首單資訊何時可用？

66,717 位客戶中有 1,976 位在 180 天內再下單。其中 920 位在首單送達前就再下單，998 位在首單最後一筆評價回覆前就再下單，兩組合計去重後為 1,001 位。在這 1,976 位中，208 位的首兩筆下單時間相同，無法確認是兩次獨立購買。此處依原規則保留同時訂單，按下單時間、訂單編號排序。未回覆評價者不計入早於評價的筆數。這項核對說明首單完整特徵可能晚於結果，不能由回溯分數推估即時行銷成效。

建立 SQLite 特徵表後執行 `python verify_timing.py`。逐客戶從已送達訂單重建標籤，與特徵表比對差異為 0。

## 🎯 重點成果
| 發現 | 說明 |
|---|---|
| **全期複購率約 3%** | 93,358 名有已送達訂單的客戶中，約 97% 只買一次。儀表板所列各批新客在首購後第 1 至 6 個月的單月留存率最高為 0.72%。 |
| **16.5%** 高價值客戶 → **31%** 營收 | 可分群測試行銷成效，再評估資源配置。 |
| **首購品類與複購率** | 以首單第一件商品歸類。首購客戶至少 400 人的 25 個品類中，180 天複購率介於 1.4% 至 9.0%，最高約為最低的 6 倍。觀察到的差異不能證明因果關係。 |
| **配送與評分** | 首單是否準時送達與 180 天內是否複購的關聯（卡方檢定，p = 0.16），以及複購與未複購兩組的首單評分分布差異（Mann–Whitney U 檢定，p = 0.25），均未達統計顯著。仍不能排除關聯。 |
| **複購名單 lift 約 1.8 倍** | 模型評分前 10% 的客戶涵蓋約 18% 的複購者。此為分層隨機切分（75/25，seed 42）的回溯排序表現，無法據此估計行銷增量。 |

## 🧠 方法與工程亮點
- **真・SQL 分析**：純 SQL 的 `NTILE` RFM 評分、window function、cohort 留存表（不是用 pandas 補算）。
- **選人時點**：模型排除跨訂單彙總的 RFM，但使用首單配送天數、準時與否及評分。這些資料在下單時尚未取得。實際應用前須固定選人時點，僅取當時已知資料，重新驗證後續複購。
- **回溯敏感度分析**　以相同 16,680 位晚期客戶測試，原模型 ROC-AUC 為 0.574。移除評分、配送天數與準時旗標後為 0.575。再要求訓練客戶的 180 天觀察窗在測試前結束，訓練人數從 50,037 降至 18,694，ROC-AUC 為 0.561，前十分位 lift 為 1.39 倍。樣本仍限事後已送達訂單。 詳見[壓力測試](docs/evaluation-report.md)。
- **可重現**：固定隨機種子、鎖定套件版本、由 raw CSV 確定性重建（`00`→`08` 一鍵跑通）。

## 🛠 技術棧
`Python 3.13` · `SQLite` · `pandas` / `numpy` · `scikit-learn` · `XGBoost` · `SHAP` · `SciPy` · `Plotly` · 自製 HTML/CSS/SVG 儀表板

## 🔬 分析流程
| 階段 | 腳本 | 做什麼 | 主要產出 |
|---|---|---|---|
| 資料契約 | `00_validate_contract.py` | 欄位 / 型別 / 缺失 / 主外鍵驗證 | `docs/data-contract.md` |
| 建庫 | `01_build_db.py` | 9 張 CSV → SQLite + `delivered` 視圖 | `data/olist.db` |
| SQL 特徵 | `02_build_features.py` | 客戶特徵表（RFM / 首單）+ cohort 留存 | DB 資料表 |
| EDA | `03_eda.py` | 分布、相關、3 個假設檢定 | `outputs/eda_report.html` |
| 分群 | `04_rfm.py` | RFM 評分箱 + K-means 對照 | `outputs/rfm_segments.html` |
| 複購建模 | `05_propensity.py` | LogReg（已送達訂單，回溯排序） | `outputs/propensity.html` |
| 模型對照 | `06_xgb_shap.py` | XGBoost + SHAP 模型歸因 | `outputs/xgb_shap.html` |
| 壓力測試 | `07_stress_test.py` | 種子 / 時間 / 移除特徵敏感度 | `docs/evaluation-report.md` |
| 成果報告 | `08_report.py` | 整合成單頁互動儀表板 | `index.html` |

## ⚙️ 環境與執行
```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# 依序執行 00 → 08；精確版本見 requirements.lock.txt
```
> 原始資料（9 張 CSV）請自 Kaggle「Brazilian E-Commerce Public Dataset by Olist」下載後放入 `raw/`。

## 📁 專案結構
- `00`–`08_*.py` — 依序執行的 pipeline
- `sql/` — SQL 腳本（schema / 特徵 / RFM / cohort）
- `src/viz.py` — 共用視覺化工具
- `config.py` — 基準日、複購窗、隨機種子、路徑（集中管理）
- `docs/`、`reports/` — 技術文件與最終報告
- `data/`、`outputs/` — 由腳本重建（不入版控）

## 📌 關鍵方法註記
- 客戶主鍵用 `customer_unique_id`（非每單變動的 `customer_id`）——Olist 最經典的陷阱。
- 複購 base rate ~3% → 視為排序 / 挖掘問題，評估看 PR-AUC / lift / top-decile，而非 Accuracy。
- 時間設計：快照日 `2018-10-17`、複購窗 180 天、首單不晚於 `2018-04-20` 的 66,717 人中，1,976 人在首購後 180 天內複購（2.96%）。僅計已送達訂單，期末複購可能低估。
