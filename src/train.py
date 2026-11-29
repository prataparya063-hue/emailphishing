"""Optimized training pipeline, elite model benchmarking, and artifact serialization for Email Phishing Detection."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from xgboost import XGBClassifier

from src.data_pipeline import (
    CLASS_NAMES,
    TARGET_COLUMN,
    get_train_test_split,
    load_and_clean_dataset,
    prepare_local_dataset,
)
from src.feature_extractor import (
    FEATURE_COLUMNS,
    HybridEmailVectorizer,
    extract_batch_features,
)

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATASET_DIR = ROOT_DIR / "dataset"

RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="notebook")


def _ensure_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)


def _bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 400,
    seed: int = RANDOM_STATE,
) -> dict[str, tuple[float, float]]:
    """Compute 95% percentile bootstrap confidence intervals for accuracy and ROC-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc_scores = np.empty(n_bootstrap, dtype=float)
    auc_scores = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ypr = y_prob[idx]
        acc_scores[i] = accuracy_score(yt, yp)
        if len(np.unique(yt)) == 2:
            auc_scores[i] = roc_auc_score(yt, ypr)
        else:
            auc_scores[i] = np.nan

    acc_low, acc_high = np.nanpercentile(acc_scores, [2.5, 97.5])
    auc_low, auc_high = np.nanpercentile(auc_scores, [2.5, 97.5])
    return {
        "accuracy_ci95": (float(acc_low), float(acc_high)),
        "roc_auc_ci95": (float(auc_low), float(auc_high)),
    }


def generate_eda_figures(clean_df: pd.DataFrame, audit_report: dict[str, Any], tab_df: pd.DataFrame) -> None:
    """Generate and save clean EDA visualizations without zero-variance or collinearity warnings."""
    # 1. Class Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    raw_counts = audit_report["raw_class_counts"]
    clean_counts = audit_report["clean_class_counts"]

    for ax, counts, title in [
        (axes[0], raw_counts, f"Raw Dataset (n={audit_report['raw_rows']:,})"),
        (axes[1], clean_counts, f"Clean Balanced Dataset (n={audit_report['clean_rows']:,})"),
    ]:
        labels = [CLASS_NAMES[0], CLASS_NAMES[1]]
        vals = [counts.get(0, 0), counts.get(1, 0)]
        bars = ax.bar(labels, vals, color=["#2E86AB", "#D64550"], width=0.55)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Number of Emails")
        ax.set_ylim(0, max(vals) * 1.18)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(vals) * 0.025,
                f"{v:,}\n({v / max(1, sum(vals)):.1%})",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
    fig.suptitle("Email Class Balance: Raw vs. Clean Preprocessed", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Pearson Correlation with Phishing Label (safe, zero-variance features already pruned)
    corr_series = tab_df.corrwith(clean_df[TARGET_COLUMN]).dropna().sort_values()
    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = ["#2E86AB" if val < 0 else "#D64550" for val in corr_series.values]
    corr_series.plot(kind="barh", ax=ax, color=colors)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_title("Correlation of Optimized Structural Threat Indicators with Phishing Label", fontweight="bold")
    ax.set_xlabel("Pearson Correlation Coefficient")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_feature_correlations.png", dpi=150)
    plt.close(fig)

    # 3. Key Feature Distributions
    key_features = [
        "UrgencyWordCount",
        "FinancialWordCount",
        "CredentialWordCount",
        "SubjectCapsRatio",
        "UrlCount",
        "HtmlTagCount",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feat in zip(axes.flat, key_features):
        legit = tab_df.loc[clean_df[TARGET_COLUMN] == 0, feat]
        phish = tab_df.loc[clean_df[TARGET_COLUMN] == 1, feat]
        upper = float(np.percentile(tab_df[feat], 98))
        ax.hist(
            [legit.clip(upper=upper), phish.clip(upper=upper)],
            bins=18,
            label=["Legitimate (0)", "Phishing (1)"],
            color=["#2E86AB", "#D64550"],
            alpha=0.82,
        )
        ax.set_title(feat, fontweight="bold")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8.5)
    fig.suptitle("Distributions of Key Email Phishing Indicators by Class (98th-Percentile Clipped)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_text_length_distributions.png", dpi=150)
    plt.close(fig)


def tune_decision_tree(
    X_train_tab: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> tuple[DecisionTreeClassifier, dict[str, Any]]:
    """Tune Decision Tree on non-collinear tabular features via GridSearchCV with cost-complexity pruning."""
    param_grid = {
        "criterion": ["entropy", "gini"],
        "max_depth": [4, 6, 8, 10, 12, 16],
        "min_samples_leaf": [1, 5, 10],
        "ccp_alpha": [0.0, 0.0005, 0.001, 0.002],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(X_train_tab, y_train)
    best_tree: DecisionTreeClassifier = grid.best_estimator_

    # Bias-variance depth curve
    depths = [2, 4, 6, 8, 10, 12, 14, 16, 20]
    depth_labels = [str(d) for d in depths]
    train_accs, cv_accs = [], []
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)
        res = cross_validate(dt, X_train_tab, y_train, cv=cv, scoring="accuracy", return_train_score=True)
        train_accs.append(float(res["train_score"].mean()))
        cv_accs.append(float(res["test_score"].mean()))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x_idx = np.arange(len(depths))
    ax.plot(x_idx, train_accs, marker="o", linewidth=2, color="#2E86AB", label="Train Accuracy")
    ax.plot(x_idx, cv_accs, marker="s", linewidth=2, color="#D64550", label="5-Fold CV Accuracy")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(depth_labels)
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Accuracy")
    ax.set_title("Decision Tree Pruning Curve: max_depth vs. 5-Fold Accuracy", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "decision_tree_pruning.png", dpi=150)
    plt.close(fig)

    # Plot top 3 levels of tree
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(
        best_tree,
        feature_names=FEATURE_COLUMNS,
        class_names=["Legitimate", "Phishing"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Tuned & Pruned Email Decision Tree (Top 3 Levels for White-Box Auditing)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "decision_tree_structure.png", dpi=150)
    plt.close(fig)

    rules_text = export_text(best_tree, feature_names=FEATURE_COLUMNS, max_depth=6)
    (REPORTS_DIR / "decision_tree_rules.txt").write_text(rules_text, encoding="utf-8")

    return best_tree, {
        "best_params": grid.best_params_,
        "best_cv_accuracy": float(grid.best_score_),
        "tree_depth": int(best_tree.get_depth()),
        "n_leaves": int(best_tree.get_n_leaves()),
        "depth_curve": [
            {"max_depth": lbl, "train_acc": tr, "cv_acc": cv_a}
            for lbl, tr, cv_a in zip(depth_labels, train_accs, cv_accs)
        ],
    }


def build_elite_candidate_models(best_tree_params: dict[str, Any]) -> dict[str, Any]:
    """Construct the optimized suite of high-performing, non-redundant classifiers."""
    return {
        "SVM (Linear Calibrated)": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=RANDOM_STATE, max_iter=2000), cv=3
        ),
        "MLP Neural Net": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            early_stopping=True,
            max_iter=200,
            random_state=RANDOM_STATE,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.08,
            num_leaves=31,
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.08,
            max_depth=6,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree (Tuned)": DecisionTreeClassifier(
            **best_tree_params, random_state=RANDOM_STATE
        ),
    }


def evaluate_and_compare(
    models: dict[str, Any],
    X_train_sp: Any,
    y_train: pd.Series,
    X_test_sp: Any,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate elite models using 5-fold CV on train set and holdout test evaluation."""
    rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    test_probs: dict[str, np.ndarray] = {}

    y_test_np = y_test.to_numpy()

    for name, est in models.items():
        print(f"  Fitting & evaluating: {name}...", flush=True)

        cv_res = cross_validate(
            est,
            X_train_sp,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1", "roc_auc"],
            n_jobs=1 if name in ("LightGBM", "XGBoost", "Random Forest") else -1,
        )

        fit_start = time.time()
        est.fit(X_train_sp, y_train)
        fit_time = time.time() - fit_start

        # Latency check (1,000 samples)
        t_inf_start = time.time()
        _ = est.predict(X_test_sp[:1000])
        inf_latency_ms = (time.time() - t_inf_start) * 1000

        # Probabilities & metrics
        if hasattr(est, "predict_proba"):
            probs = est.predict_proba(X_test_sp)[:, 1]
        elif hasattr(est, "decision_function"):
            df_vals = est.decision_function(X_test_sp)
            probs = 1 / (1 + np.exp(-df_vals))
        else:
            probs = est.predict(X_test_sp).astype(float)

        preds = (probs >= 0.5).astype(int)

        fitted_models[name] = est
        test_probs[name] = probs

        cis = _bootstrap_ci(y_test_np, preds, probs, n_bootstrap=400)

        rows.append(
            {
                "Model": name,
                "CV_Accuracy": float(cv_res["test_accuracy"].mean()),
                "CV_Accuracy_Std": float(cv_res["test_accuracy"].std()),
                "CV_F1": float(cv_res["test_f1"].mean()),
                "CV_ROC_AUC": float(cv_res["test_roc_auc"].mean()),
                "Test_Accuracy": float(accuracy_score(y_test_np, preds)),
                "Test_Acc_CI95_Low": cis["accuracy_ci95"][0],
                "Test_Acc_CI95_High": cis["accuracy_ci95"][1],
                "Test_Precision": float(precision_score(y_test_np, preds, zero_division=0)),
                "Test_Recall": float(recall_score(y_test_np, preds, zero_division=0)),
                "Test_F1": float(f1_score(y_test_np, preds, zero_division=0)),
                "Test_ROC_AUC": float(roc_auc_score(y_test_np, probs)),
                "Test_PR_AUC": float(average_precision_score(y_test_np, probs)),
                "Fit_Time_Sec": float(fit_time),
                "Inf_ms_per_1k": float(inf_latency_ms),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(by="Test_Accuracy", ascending=False).reset_index(drop=True)
    return results_df, fitted_models, test_probs


def generate_evaluation_figures(
    results_df: pd.DataFrame,
    fitted_models: dict[str, Any],
    test_probs: dict[str, np.ndarray],
    y_test: pd.Series,
    best_model_name: str,
    vectorizer: HybridEmailVectorizer,
) -> None:
    """Generate and save publication-quality performance graphs."""
    # 1. Comparison bar chart
    plot_df = results_df.sort_values("Test_Accuracy", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y_pos = np.arange(len(plot_df))
    h = 0.28
    ax.barh(y_pos - h, plot_df["Test_Accuracy"], height=h, label="Holdout Test Accuracy", color="#2A9D8F")
    ax.barh(y_pos, plot_df["Test_F1"], height=h, label="Holdout Test F1", color="#264653")
    ax.barh(y_pos + h, plot_df["Test_ROC_AUC"], height=h, label="Holdout ROC-AUC", color="#E76F51")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["Model"], fontsize=10)
    ax.set_xlim(0.92, 1.015)
    ax.set_xlabel("Score")
    ax.set_title("Optimized Model Portfolio: Held-Out Test Evaluation (n=2,400)", fontweight="bold")
    ax.legend(loc="lower right")
    for idx, acc in enumerate(plot_df["Test_Accuracy"]):
        ax.text(acc + 0.001, idx - h, f"{acc:.3f}", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrices for Key Models
    cm_models = [best_model_name, "SVM (Linear Calibrated)", "LightGBM", "Logistic Regression"]
    cm_models = list(dict.fromkeys(cm_models))[:4]
    fig, axes = plt.subplots(1, len(cm_models), figsize=(4.3 * len(cm_models), 3.8))
    if len(cm_models) == 1:
        axes = [axes]
    for ax, mname in zip(axes, cm_models):
        y_pred = (test_probs[mname] >= 0.5).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Legit (0)", "Phish (1)"],
            yticklabels=["Legit (0)", "Phish (1)"],
            ax=ax,
        )
        ax.set_title(f"{mname}\nAcc={accuracy_score(y_test, y_pred):.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices on Held-Out Test Set", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 3. ROC & PR Curves
    curve_models = ["SVM (Linear Calibrated)", "LightGBM", "XGBoost", "Logistic Regression", "Decision Tree (Tuned)"]
    colors = ["#2A9D8F", "#D64550", "#9B59B6", "#7F8C8D", "#E67E22"]
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.2))
    for mname, col in zip(curve_models, colors):
        if mname not in test_probs:
            continue
        probs = test_probs[mname]
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec_c, rec_c, _ = precision_recall_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        ax_roc.plot(fpr, tpr, label=f"{mname} (AUC={auc_val:.4f})", color=col, linewidth=1.8)
        ax_pr.plot(rec_c, prec_c, label=f"{mname} (AP={ap_val:.4f})", color=col, linewidth=1.8)

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax_roc.set_title("ROC Curves (Holdout Test)", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8.5)

    ax_pr.set_title("Precision-Recall Curves (Holdout Test)", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 4. Feature Importance
    feature_names = list(vectorizer.tfidf.get_feature_names_out()) + FEATURE_COLUMNS
    est = fitted_models[best_model_name]
    if hasattr(est, "feature_importances_"):
        raw_imp = est.feature_importances_.astype(float)
        raw_imp = raw_imp / max(1e-9, raw_imp.sum())
        imp_series = pd.Series(raw_imp, index=feature_names).sort_values(ascending=True)
    elif hasattr(est, "coef_"):
        coefs = np.abs(est.coef_[0])
        imp_series = pd.Series(coefs / coefs.sum(), index=feature_names).sort_values(ascending=True)
    else:
        imp_series = pd.Series(np.ones(15), index=FEATURE_COLUMNS[:15])

    fig, ax = plt.subplots(figsize=(10, 6.2))
    imp_series.tail(20).plot(kind="barh", ax=ax, color="#2A9D8F")
    ax.set_title(f"{best_model_name}: Top 20 Most Predictive Phishing Words & Structural Indicators", fontweight="bold")
    ax.set_xlabel("Relative Feature Importance Weight")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def run_training_pipeline() -> dict[str, Any]:
    """Execute optimized email phishing training pipeline."""
    _ensure_dirs()

    print("Step 1: Preparing & loading email dataset...", flush=True)
    prepare_local_dataset()
    clean_df, audit_report = load_and_clean_dataset()
    print(f"  Clean rows: {audit_report['clean_rows']} | Class balance: {audit_report['clean_class_counts']}", flush=True)

    print("Step 2: Vectorized structural feature extraction & generating clean EDA figures...", flush=True)
    tab_df = extract_batch_features(clean_df)
    generate_eda_figures(clean_df, audit_report, tab_df)

    print("Step 3: Performing stratified 80/20 train/test split...", flush=True)
    X_train, X_test, y_train, y_test = get_train_test_split(clean_df, test_size=0.2, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("Step 4: Tuning Decision Tree with Cost-Complexity Pruning...", flush=True)
    X_train_tab = tab_df.loc[X_train.index]
    best_tree, dt_summary = tune_decision_tree(X_train_tab, y_train, cv)
    print(f"  Best Tree params: {dt_summary['best_params']} | CV Acc: {dt_summary['best_cv_accuracy']:.4f}", flush=True)

    print("Step 5: Fitting Hybrid Vectorizer (2,500 TF-IDF + 16 Scaled Features)...", flush=True)
    vectorizer = HybridEmailVectorizer(max_features=2500, ngram_range=(1, 2))
    X_train_sp = vectorizer.fit_transform(X_train)
    X_test_sp = vectorizer.transform(X_test)
    print(f"  Optimized feature space shape: {X_train_sp.shape}", flush=True)

    print("Step 6: Benchmarking optimized elite model portfolio across 5-fold CV & Holdout Test...", flush=True)
    models = build_elite_candidate_models(dt_summary["best_params"])
    results_df, fitted_models, test_probs = evaluate_and_compare(
        models, X_train_sp, y_train, X_test_sp, y_test, cv
    )

    best_by_cv = results_df.sort_values(by=["CV_Accuracy", "CV_ROC_AUC"], ascending=False).iloc[0]
    best_model_name = str(best_by_cv["Model"])
    print(f"\nSelected Best Overall Model (by 5-fold CV): {best_model_name}", flush=True)
    print(results_df[["Model", "CV_Accuracy", "Test_Accuracy", "Test_F1", "Test_ROC_AUC"]].to_string(index=False), flush=True)

    print("\nStep 7: Generating evaluation figures & saving artifacts...", flush=True)
    generate_evaluation_figures(results_df, fitted_models, test_probs, y_test, best_model_name, vectorizer)

    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # Save artifacts
    dt_path = MODELS_DIR / "decision_tree_tuned.joblib"
    rf_path = MODELS_DIR / "random_forest.joblib"
    best_path = MODELS_DIR / "best_model.joblib"
    suite_path = MODELS_DIR / "model_suite.joblib"
    vec_path = MODELS_DIR / "vectorizer.joblib"

    joblib.dump(fitted_models["Decision Tree (Tuned)"], dt_path, compress=3)
    joblib.dump(fitted_models["Random Forest"], rf_path, compress=3)
    joblib.dump(fitted_models[best_model_name], best_path, compress=3)
    joblib.dump(vectorizer, vec_path, compress=3)

    app_suite = {name: fitted_models[name] for name in results_df["Model"].tolist() if name in fitted_models}
    joblib.dump(app_suite, suite_path, compress=3)

    # Holdout predictions
    holdout_eval_df = X_test.copy()
    holdout_eval_df[TARGET_COLUMN] = y_test.values
    holdout_eval_df["BestModel_Prob"] = test_probs[best_model_name]
    holdout_eval_df["SVM_Prob"] = test_probs.get("SVM (Linear Calibrated)", test_probs[best_model_name])
    holdout_eval_df["RandomForest_Prob"] = test_probs["Random Forest"]
    holdout_eval_df.to_csv(REPORTS_DIR / "holdout_predictions.csv", index=False)

    pipeline_report: dict[str, Any] = {
        "tabular_features": FEATURE_COLUMNS,
        "best_model_name": best_model_name,
        "decision_tree_summary": dt_summary,
        "dataset_audit": audit_report,
        "split_sizes": {"train": int(len(X_train)), "test": int(len(X_test))},
        "artifact_sizes_kb": {
            "decision_tree_tuned.joblib": round(dt_path.stat().st_size / 1024, 1),
            "random_forest.joblib": round(rf_path.stat().st_size / 1024, 1),
            "best_model.joblib": round(best_path.stat().st_size / 1024, 1),
            "vectorizer.joblib": round(vec_path.stat().st_size / 1024, 1),
            "model_suite.joblib": round(suite_path.stat().st_size / 1024, 1),
        },
        "leaderboard": results_df.to_dict(orient="records"),
    }
    (REPORTS_DIR / "pipeline_report.json").write_text(
        json.dumps(pipeline_report, indent=2), encoding="utf-8"
    )
    print("Optimized Training Pipeline Completed Successfully!", flush=True)
    return pipeline_report


if __name__ == "__main__":
    run_training_pipeline()
