from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_train_test_datasets
from src.metrics import (
    CONTACT_COST,
    MARGIN_PER_ORDER,
    compute_metrics,
    evaluate_business_profit,
    profit_at_threshold,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

META_COLS = ["customer_unique_id", "cutoff_date", "target"]
CAT_COLS = ["customer_state", "top_category"]
RANDOM_STATE = 42
N_SPLITS = 5


def prepare_lgb_frames(
    X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_tr, X_va, X_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for col in CAT_COLS:
        cats = pd.Index(X_tr[col].astype(str).unique()).union(pd.Index(["__other__"]))
        for frame in (X_tr, X_va, X_te):
            s = frame[col].astype(str)
            s = s.where(s.isin(cats), "__other__")
            frame[col] = pd.Categorical(s, categories=cats)
    return X_tr, X_va, X_te


def prepare_str_cats(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in CAT_COLS:
        out[col] = out[col].astype(str).fillna("unknown")
    return out


def train_logreg(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: pd.DataFrame,
    num_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    X_tr_all = prepare_str_cats(X_train)
    X_te_all = prepare_str_cats(X_test)

    def make_pipe() -> Pipeline:
        pre = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    num_cols,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=30)),
                        ]
                    ),
                    CAT_COLS,
                ),
            ]
        )
        return Pipeline(
            [
                ("pre", pre),
                (
                    "clf",
                    LogisticRegression(
                        C=0.05,
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    cv = StratifiedGroupKFold(n_splits=N_SPLITS)
    oof = np.zeros(len(X_train), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)

    for tr_idx, va_idx in cv.split(X_tr_all, y_train, groups=groups):
        pipe = make_pipe()
        pipe.fit(X_tr_all.iloc[tr_idx], y_train[tr_idx])
        oof[va_idx] = pipe.predict_proba(X_tr_all.iloc[va_idx])[:, 1]
        test_preds += pipe.predict_proba(X_te_all)[:, 1] / N_SPLITS

    return oof, test_preds


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, lgb.LGBMClassifier]:
    cv = StratifiedGroupKFold(n_splits=N_SPLITS)
    oof = np.zeros(len(X_train), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)
    first_model = None

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train, groups=groups)):
        X_tr, X_va, X_te = prepare_lgb_frames(
            X_train.iloc[tr_idx], X_train.iloc[va_idx], X_test
        )
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1500,
            learning_rate=0.02,
            max_depth=4,
            num_leaves=12,
            min_child_samples=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=RANDOM_STATE + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_train[tr_idx],
            eval_set=[(X_va, y_train[va_idx])],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        oof[va_idx] = model.predict_proba(X_va)[:, 1]
        test_preds += model.predict_proba(X_te)[:, 1] / N_SPLITS
        if fold == 0:
            first_model = model

    return oof, test_preds, first_model


def train_catboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, CatBoostClassifier]:
    X_tr_all = prepare_str_cats(X_train)
    X_te_all = prepare_str_cats(X_test)

    cv = StratifiedGroupKFold(n_splits=N_SPLITS)
    oof = np.zeros(len(X_train), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)
    first_model = None

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_tr_all, y_train, groups=groups)):
        model = CatBoostClassifier(
            loss_function="Logloss",
            iterations=1500,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=15.0,
            eval_metric="Logloss",
            random_seed=RANDOM_STATE + fold,
            verbose=False,
        )
        model.fit(
            X_tr_all.iloc[tr_idx],
            y_train[tr_idx],
            cat_features=CAT_COLS,
            eval_set=(X_tr_all.iloc[va_idx], y_train[va_idx]),
            early_stopping_rounds=100,
            verbose=False,
        )
        oof[va_idx] = model.predict_proba(X_tr_all.iloc[va_idx])[:, 1]
        test_preds += model.predict_proba(X_te_all)[:, 1] / N_SPLITS
        if fold == 0:
            first_model = model

    return oof, test_preds, first_model


def save_pr_roc_plot(y_test: np.ndarray, test_preds_map: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    base_rate = y_test.mean()
    axes[0].axhline(base_rate, color="gray", linestyle="--", label=f"Baseline ({base_rate:.4f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random (0.50)")

    for name, preds in test_preds_map.items():
        prec, rec, _ = precision_recall_curve(y_test, preds)
        fpr, tpr, _ = roc_curve(y_test, preds)
        m = compute_metrics(y_test, preds)
        axes[0].plot(rec, prec, lw=2, label=f"{name} (PR-AUC={m['pr_auc']:.4f})")
        axes[1].plot(fpr, tpr, lw=2, label=f"{name} (ROC-AUC={m['roc_auc']:.4f})")

    axes[0].set_title("Precision-Recall Curve (Out-of-Time Test)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 0.12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("ROC Curve (Out-of-Time Test)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "02_pr_roc_curves.png", dpi=150)
    plt.close()


def save_profit_plot(
    y_test: np.ndarray,
    best_name: str,
    best_preds: np.ndarray,
    cv_threshold: float,
) -> None:
    biz = evaluate_business_profit(y_test, best_preds)
    cv_profit, cv_share = profit_at_threshold(y_test, best_preds, cv_threshold)
    bayes_thr = CONTACT_COST / MARGIN_PER_ORDER

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(biz["thresholds"], biz["profits"], lw=2.2, color="#1f77b4", label="Out-of-Time Test Profit Curve")
    ax.axhline(0, color="black", linestyle=":", alpha=0.6)
    ax.axvline(
        cv_threshold,
        color="#d62728",
        linestyle="--",
        lw=2,
        label=f"CV-selected thr={cv_threshold:.4f} | Test Profit={cv_profit:,.0f} BRL ({cv_share*100:.1f}% users)",
    )
    ax.axvline(
        bayes_thr,
        color="#2ca02c",
        linestyle="-.",
        lw=1.5,
        label=f"Theoretical Bayes thr (cost/margin)={bayes_thr:.4f}",
    )
    ax.set_xlim(0.002, min(0.08, float(biz["thresholds"].max())))
    ax.set_ylim(min(-3000, float(biz["profits"].min()) * 0.2), float(biz["profits"].max()) * 1.25 + 100)
    ax.set_title(f"Expected Retention Campaign Profit ({best_name})")
    ax.set_xlabel("Probability Threshold")
    ax.set_ylabel("Net Profit (BRL)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "04_business_profit.png", dpi=150)
    plt.close()


def save_shap_plot(
    best_tree_name: str,
    model: object,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> None:
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(
        len(X_test), size=min(3000, len(X_test)), replace=False
    )
    X_sample = X_test.iloc[sample_idx].copy()

    if best_tree_name == "CatBoost":
        X_cb = prepare_str_cats(X_sample)
        pool = Pool(X_cb, cat_features=CAT_COLS)
        shap_vals = model.get_feature_importance(pool, type="ShapValues")[:, :-1]
    else:
        _, _, X_lgb = prepare_lgb_frames(X_train, X_sample, X_sample)
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_lgb)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif getattr(shap_vals, "ndim", 2) == 3:
            shap_vals = shap_vals[:, :, 1]

    X_display = X_sample.copy()
    for col in CAT_COLS:
        X_display[col] = pd.Categorical(X_display[col].astype(str)).codes

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_display, max_display=15, show=False)
    plt.title(f"Top-15 Feature Impact on Repeat Purchase ({best_tree_name} SHAP)")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "03_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    print("1/5 Загрузка и построение временных срезов...")
    train_df, test_df = build_train_test_datasets()

    feature_cols = [c for c in train_df.columns if c not in META_COLS]
    num_cols = [c for c in feature_cols if c not in CAT_COLS]

    X_train = train_df[feature_cols]
    y_train = train_df["target"].to_numpy()
    groups = train_df["customer_unique_id"].to_numpy()

    X_test = test_df[feature_cols]
    y_test = test_df["target"].to_numpy()

    print("2/5 Обучение LogisticRegression (5-fold StratifiedGroupKFold)...")
    lr_oof, lr_test = train_logreg(X_train, y_train, groups, X_test, num_cols)

    print("3/5 Обучение LightGBM...")
    lgb_oof, lgb_test, lgb_model = train_lightgbm(X_train, y_train, groups, X_test)

    print("4/5 Обучение CatBoost...")
    cb_oof, cb_test, cb_model = train_catboost(X_train, y_train, groups, X_test)

    # Блендинг: усредняем откалиброванные вероятности (40% CatBoost + 35% LightGBM + 25% LogReg)
    blend_oof = 0.40 * cb_oof + 0.25 * lgb_oof + 0.35 * lr_oof
    blend_test = 0.40 * cb_test + 0.25 * lgb_test + 0.35 * lr_test

    results_oof = {
        "LogisticRegression": lr_oof,
        "LightGBM": lgb_oof,
        "CatBoost": cb_oof,
        "Ensemble_Blend": blend_oof,
    }
    results_test = {
        "LogisticRegression": lr_test,
        "LightGBM": lgb_test,
        "CatBoost": cb_test,
        "Ensemble_Blend": blend_test,
    }

    rows = []
    cv_thresholds: dict[str, float] = {}
    for name in ["LogisticRegression", "LightGBM", "CatBoost", "Ensemble_Blend"]:
        cv_m = compute_metrics(y_train, results_oof[name])
        cv_thr = cv_m["threshold"]
        cv_thresholds[name] = cv_thr
        # Честная оценка прибыли на Out-of-Time Test строго по порогу, выбранному на CV
        te_m = compute_metrics(y_test, results_test[name], threshold=cv_thr)
        rows.append(
            {
                "Model": name,
                "CV_PR_AUC": round(cv_m["pr_auc"], 4),
                "Test_PR_AUC": round(te_m["pr_auc"], 4),
                "CV_ROC_AUC": round(cv_m["roc_auc"], 4),
                "Test_ROC_AUC": round(te_m["roc_auc"], 4),
                "Test_Brier": round(te_m["brier"], 5),
                "Lift@5%": round(te_m["lift_at_5pct"], 2),
                "Lift@10%": round(te_m["lift_at_10pct"], 2),
                "Recall@10%": round(te_m["recall_at_10pct"], 3),
                "CV_Thr": round(cv_thr, 4),
                "Test_Profit_BRL": round(te_m["profit_brl"], 0),
                "Targeted_%": round(te_m["targeted_share"] * 100, 1),
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(ARTIFACTS_DIR / "metrics_summary.csv", index=False)

    print("\n=== Итоговое сравнение моделей (Out-of-Time Test, порог выбран на CV) ===")
    print(summary_df.to_string(index=False))

    best_row = summary_df.sort_values("CV_PR_AUC", ascending=False).iloc[0]
    best_name = str(best_row["Model"])
    best_tree_name = (
        "CatBoost"
        if summary_df.loc[summary_df["Model"] == "CatBoost", "CV_PR_AUC"].values[0]
        >= summary_df.loc[summary_df["Model"] == "LightGBM", "CV_PR_AUC"].values[0]
        else "LightGBM"
    )
    best_tree_model = cb_model if best_tree_name == "CatBoost" else lgb_model

    print(f"\n5/5 Сохранение графиков в artifacts/ (лучшая модель по CV: {best_name})...")
    save_pr_roc_plot(y_test, results_test)
    save_profit_plot(y_test, best_name, results_test[best_name], cv_thresholds[best_name])
    save_shap_plot(best_tree_name, best_tree_model, X_train, X_test)

    biz_all = evaluate_business_profit(y_test, results_test[best_name])
    honest_profit, _ = profit_at_threshold(y_test, results_test[best_name], cv_thresholds[best_name])
    print(f"Теоретический порог Байеса (cost/margin): {CONTACT_COST / MARGIN_PER_ORDER:.4f}")
    print(f"Прибыль при рассылке всем (Send-All):     {biz_all['send_all_profit_brl']:,.0f} BRL")
    print(f"Честная прибыль на Test ({best_name}):    {honest_profit:,.0f} BRL")
    print("Готово! Артефакты сохранены в папке artifacts/.")


if __name__ == "__main__":
    main()
