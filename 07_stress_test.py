"""階段四：壓力測試（穩健性 / 敏感度分析）。

對模塊四交付模型 LogReg(B) 做三項壓力測試：
  1. 種子穩定度：5 個不同切分種子，ROC / lift 的 mean±std。
  2. 時間泛化：依首單日期切分（早 75% 訓練 → 晚 25% 測試）。
  3. 移除品類：量化 first_category 對效能的貢獻。
產出 docs/evaluation-report.md。

Run:  ./.venv/Scripts/python.exe 07_stress_test.py
"""
from __future__ import annotations

import sqlite3
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SEED = config.RANDOM_SEED
NUM = ["log_first_order_value", "first_review_score", "first_delivery_days",
       "first_item_count", "first_freight_ratio"]
BIN = ["first_on_time"]
CAT = ["customer_state", "first_category", "first_order_month"]


def pipe(cat_cols, *, order_only=False):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), [NUM[0], NUM[3], NUM[4]] if order_only else NUM),
        ("bin", SimpleImputer(strategy="most_frequent"), [] if order_only else BIN),
        ("cat", OneHotEncoder(min_frequency=200, handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("pre", pre),
                     ("lr", LogisticRegression(class_weight="balanced",
                                               max_iter=1000, random_state=SEED))])


def lift10(y, p, base):
    ys = y.values[np.argsort(-p)]
    top = max(1, int(0.10 * len(ys)))
    return ys[:top].mean() / base


def main() -> None:
    con = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql(
        "SELECT m.*, cf.first_order_ts FROM model_features m "
        "JOIN customer_features cf USING(customer_unique_id)", con)
    con.close()
    df["log_first_order_value"] = np.log1p(df["first_order_value"])
    y = df["repurchase_180d"].astype(int)
    X = df[NUM + BIN + CAT]
    base = y.mean()
    # seed-42 基準（重算，不寫死，避免特徵變更後失準）
    Xtr0, Xte0, ytr0, yte0 = train_test_split(X, y, test_size=.25, stratify=y, random_state=SEED)
    p0 = pipe(CAT).fit(Xtr0, ytr0).predict_proba(Xte0)[:, 1]
    roc0, lift0 = roc_auc_score(yte0, p0), lift10(yte0, p0, base)
    lines = ["# 評估與壓力測試報告（階段四）\n",
             f"交付模型：LogReg(class_weight='balanced')，特徵見 experiment-tracking。",
             f"建模集 {len(df):,}，正樣本率 {base*100:.2f}%。含配送與評分，75/25 分層隨機切分（seed=42）回溯 ROC-AUC {roc0:.3f} / lift {lift0:.2f}×。\n"]

    # 1. 種子穩定度
    rocs, lifts = [], []
    for s in [1, 2, 3, 4, 5]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=s)
        p = pipe(CAT).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        rocs.append(roc_auc_score(yte, p)); lifts.append(lift10(yte, p, base))
    print(f"[1] 種子穩定度: ROC {np.mean(rocs):.3f}±{np.std(rocs):.3f}, "
          f"lift {np.mean(lifts):.2f}±{np.std(lifts):.2f}")
    lines.append(f"## 1. 種子穩定度（5 個切分種子）\n"
                 f"- ROC-AUC = **{np.mean(rocs):.3f} ± {np.std(rocs):.3f}**；"
                 f"top-decile lift = **{np.mean(lifts):.2f} ± {np.std(lifts):.2f}**。\n"
                 "- ± 為切分種子 1–5 的標準差，不能當成信賴區間。\n")

    # 2. 時間泛化（依首單日期）
    dfx = df.sort_values("first_order_ts").reset_index(drop=True)
    cut = int(0.75 * len(dfx))
    tr, te = dfx.iloc[:cut], dfx.iloc[cut:]
    p = pipe(CAT).fit(tr[NUM + BIN + CAT], tr["repurchase_180d"]).predict_proba(te[NUM + BIN + CAT])[:, 1]
    roc_t = roc_auc_score(te["repurchase_180d"], p)
    lift_t = lift10(te["repurchase_180d"].astype(int), p, te["repurchase_180d"].mean())
    print(f"[2] 時間切分: ROC {roc_t:.3f}, lift {lift_t:.2f} "
          f"(測試期正樣本率 {te['repurchase_180d'].mean()*100:.2f}%)")
    lines.append(f"## 2. 時間泛化（早 75% 訓練 → 晚 25% 測試）\n"
                 f"- ROC-AUC = **{roc_t:.3f}**，top-decile lift = **{lift_t:.2f}**"
                 f"（測試期正樣本率 {te['repurchase_180d'].mean()*100:.2f}%）。\n"
                 "- 仍含評分及配送資訊，早期客戶的 180 天觀察窗也可能與測試期重疊。\n")

    # Keep the same test customers. First remove later fields, then enforce
    # a complete purchase window before the earliest test purchase.
    first = pd.Timestamp(te.first_order_ts.min())
    matured = tr[pd.to_datetime(tr.first_order_ts) + pd.Timedelta(days=180) < first]
    lines.append("### 同一批晚期客戶的時點敏感度分析\n"
                 f"測試起點 {first}，共 {len(te):,} 人。移除評分、配送天數與準時旗標，"
                 "保留首單金額、件數、運費比、州、品類及月份。\n")
    for label, train in [('移除事後欄位', tr), ('再限制訓練標籤觀察窗', matured)]:
        reduced = pipe(CAT, order_only=True)
        reduced.fit(train[NUM + BIN + CAT], train.repurchase_180d)
        names = list(reduced.named_steps['pre'].get_feature_names_out())
        assert not any(c in v for c in [NUM[1], NUM[2], *BIN] for v in names)
        q = reduced.predict_proba(te[NUM + BIN + CAT])[:, 1]
        truth = te.repurchase_180d.astype(int)
        lines.append(f"- {label}，訓練 {len(train):,} 人，ROC-AUC {roc_auc_score(truth, q):.3f}，"
                     f"前十分位 lift {lift10(truth, q, truth.mean()):.2f} 倍。")
    lines.append("\n第二項要求首單加 180 天嚴格早於測試起點。樣本仍限事後已送達訂單，"
                 "無法確定當時是否已知送達狀態。此為同一資料的補充分析。\n")

    # 3. 移除品類
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=SEED)
    p = pipe(["customer_state", "first_order_month"]).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    roc_nc = roc_auc_score(yte, p)
    print(f"[3] 移除品類: ROC {roc_nc:.3f} (vs {roc0:.3f}, 依未四捨五入值計算下降 {roc0-roc_nc:.3f})")
    lines.append(f"## 3. 移除首單品類特徵\n"
                 f"- ROC-AUC = **{roc_nc:.3f}**（vs 含品類 {roc0:.3f}，依未四捨五入值計算下降 {roc0-roc_nc:.3f}）。\n"
                 "- 本次隨機切分移除品類後分數下降。這個差異不能推算改變品類的因果效果。\n")

    lines.append("## 4. 可重現性\n"
                 "- Python 3.13.3；套件版本見 requirements.lock.txt。\n"
                 "- 主要切分 seed 42，敏感度分析另用 1 至 5。\n"
                 "- 資料由 raw CSV 確定性重建（00→07 腳本依序可跑）。\n")
    lines.append("## 5. 標籤觀察性註記（獨立程式碼審查發現）\n"
                 "- 複購標籤以「第二筆 *delivered* 訂單」偵測，但 cutoff 以「購買日」計算。"
                 "觀察窗末端尚未送達的訂單可能漏計。複購率可能偏低，排序指標的偏誤方向未定。\n")
    lines.append("## 總結\n切分方式和特徵時點會影響結果。這些分數無法界定預測上限或估算行銷效益。\n")

    (config.ROOT / "docs" / "evaluation-report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {config.ROOT / 'docs' / 'evaluation-report.md'}")


if __name__ == "__main__":
    main()
