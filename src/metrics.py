from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

MARGIN_PER_ORDER = 35.0
CONTACT_COST = 0.5


def lift_and_recall_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k_fraction: float = 0.10,
) -> tuple[float, float, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_top = max(1, int(len(y_true) * k_fraction))
    top_idx = np.argsort(y_score)[::-1][:n_top]

    base_rate = float(y_true.mean())
    precision_at_k = float(y_true[top_idx].mean())
    recall_at_k = float(y_true[top_idx].sum() / max(1, y_true.sum()))
    lift_at_k = precision_at_k / base_rate if base_rate > 0 else 0.0
    return lift_at_k, recall_at_k, precision_at_k


def profit_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    margin_per_order: float = MARGIN_PER_ORDER,
    contact_cost: float = CONTACT_COST,
) -> tuple[float, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pred = y_score >= threshold
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    profit = tp * (margin_per_order - contact_cost) - fp * contact_cost
    return float(profit), float(pred.mean())


def evaluate_business_profit(
    y_true: np.ndarray,
    y_score: np.ndarray,
    margin_per_order: float = MARGIN_PER_ORDER,
    contact_cost: float = CONTACT_COST,
) -> dict[str, float | np.ndarray]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    q_grid = np.quantile(y_score, np.linspace(0.50, 0.998, 180))
    lin_grid = np.linspace(0.002, min(0.25, float(y_score.max())), 120)
    thresholds = np.unique(np.concatenate([lin_grid, q_grid]))

    profits = []
    targeted_shares = []
    for thr in thresholds:
        p, share = profit_at_threshold(y_true, y_score, float(thr), margin_per_order, contact_cost)
        profits.append(p)
        targeted_shares.append(share)

    profits_arr = np.asarray(profits)
    shares_arr = np.asarray(targeted_shares)
    best_idx = int(np.argmax(profits_arr))

    send_all_profit, _ = profit_at_threshold(y_true, y_score, -1.0, margin_per_order, contact_cost)

    return {
        "best_threshold": float(thresholds[best_idx]),
        "best_profit_brl": float(profits_arr[best_idx]),
        "best_targeted_share": float(shares_arr[best_idx]),
        "send_all_profit_brl": float(send_all_profit),
        "thresholds": thresholds,
        "profits": profits_arr,
        "targeted_shares": shares_arr,
    }


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    pr_auc = float(average_precision_score(y_true, y_score))
    roc_auc = float(roc_auc_score(y_true, y_score))
    brier = float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0)))
    lift_10, recall_10, prec_10 = lift_and_recall_at_k(y_true, y_score, k_fraction=0.10)
    lift_05, recall_05, _ = lift_and_recall_at_k(y_true, y_score, k_fraction=0.05)

    if threshold is None:
        biz = evaluate_business_profit(y_true, y_score)
        thr = float(biz["best_threshold"])
        profit_brl = float(biz["best_profit_brl"])
        targeted_share = float(biz["best_targeted_share"])
    else:
        thr = float(threshold)
        profit_brl, targeted_share = profit_at_threshold(y_true, y_score, thr)

    f1 = float(f1_score(y_true, (y_score >= thr).astype(int), zero_division=0))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
        "lift_at_5pct": lift_05,
        "lift_at_10pct": lift_10,
        "recall_at_10pct": recall_10,
        "precision_at_10pct": prec_10,
        "f1_at_thr": f1,
        "threshold": thr,
        "profit_brl": profit_brl,
        "targeted_share": targeted_share,
    }
