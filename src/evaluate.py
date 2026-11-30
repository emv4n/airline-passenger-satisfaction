"""Evaluation: test-set metrics, reference baselines, comparison figures and permutation importance."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_validate

from src.model import RuleClassifier
from src.train import cross_validation
from src.visualization import SPLIT_COLORS, TARGET_NAMES, save_figure

# Categorical colours, always in this order (checked for colour-blind separation on a white background).
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def classification_metrics(model, X, y):
    """Accuracy, precision, recall and F1 of the positive class (satisfied), and ROC-AUC."""
    predicted = model.predict(X)
    probability = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted),
        "recall": recall_score(y, predicted),
        "f1": f1_score(y, predicted),
        "roc_auc": roc_auc_score(y, probability),
    }


def results_table(results, X_test, y_test):
    """One row per model: chosen hyperparameters, cross-validation scores and test scores."""
    rows = []
    for name, result in results.items():
        row = {"model": name, "best_params": result["best_params"], "search_seconds": round(result["seconds"], 1)}
        row.update({f"cv_{metric}": value for metric, value in result["cv_scores"].items()})
        row.update({f"test_{metric}": value for metric, value in
                    classification_metrics(result["model"], X_test, y_test).items()})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def plot_model_comparison(table, metric, figures_dir=None):
    """Cross-validation and test score of each model for one metric."""
    scores = table[[f"cv_{metric}", f"test_{metric}"]].sort_values(f"cv_{metric}")
    scores.columns = ["cross-validation (train)", "test"]
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(scores) + 1.5))
    scores.plot.barh(ax=ax, color=["#9aa5b1", "#2a7ab0"], width=0.75)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    low = scores.min().min()
    ax.set(xlim=(max(0, low - 0.05), 1.0), xlabel=metric, ylabel="", title=f"Model comparison ({metric})")
    ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, figures_dir, f"13_model_comparison_{metric}")
    return fig


def summarize_folds(folds, table, metric):
    """Mean train and validation scores, overfitting gap, fold-to-fold deviation and test score of each model."""
    grouped = folds.groupby("model")
    summary = pd.DataFrame({
        "train": grouped[f"train_{metric}"].mean(),
        "validation": grouped[f"validation_{metric}"].mean(),
        "validation std": grouped[f"validation_{metric}"].std(),
        "test": table[f"test_{metric}"],
        "fit seconds": grouped["fit_seconds"].mean(),
    })
    summary.insert(3, "train - validation", summary["train"] - summary["validation"])
    return summary.sort_values("validation", ascending=False)


def plot_train_validation_test(summary, metric, figures_dir=None):
    """Train, validation and test score of each model on one line: the line length is the overfitting gap."""
    ordered = summary.sort_values("validation")
    rows = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(ordered) + 1.6))
    ax.hlines(rows, ordered["validation"], ordered["train"], color="#c3c9d0", linewidth=2, zorder=1)
    # Small vertical shifts keep the three markers visible when the scores are almost equal.
    for name, marker, shift in (("train", "o", 0.2), ("validation", "s", 0), ("test", "D", -0.2)):
        ax.scatter(ordered[name], rows + shift, s=60, marker=marker, color=SPLIT_COLORS[name], edgecolor="white",
                   linewidth=1.2, label=name, zorder=3)
    ax.set_yticks(rows, [label(name) for name in ordered.index])
    metric_name = metric.replace("_", " ").upper()
    ax.set(xlabel=f"{metric_name} score", title=f"Train, validation and test {metric_name} of each model")
    ax.legend(loc="lower right")
    sns.despine(ax=ax)
    save_figure(fig, figures_dir, "24_train_validation_test")
    return fig


def baseline_table(X_train, y_train, X_test, y_test, config):
    """Scores reached without a trained model: always answering "dissatisfied", and single-question rules.

    The rules are measured on the same 5 validation folds as the models (nothing is learned, so the
    training part of each fold is not used) and on the test set.
    """
    baselines = {
        "always 'neutral or dissatisfied'": DummyClassifier(strategy="most_frequent"),
        "business travel -> satisfied": RuleClassifier("type_of_travel", value="Business travel"),
        "online boarding rated 4 or 5 -> satisfied": RuleClassifier("online_boarding", minimum=4),
    }
    scoring = {"accuracy": "accuracy", "f1": make_scorer(f1_score, zero_division=0)}
    rows = {}
    for name, baseline in baselines.items():
        scores = cross_validate(baseline, X_train, y_train, cv=cross_validation(config), scoring=scoring)
        predicted = baseline.fit(X_train, y_train).predict(X_test)
        rows[name] = {"validation accuracy": scores["test_accuracy"].mean(), "validation f1": scores["test_f1"].mean(),
                      "test accuracy": accuracy_score(y_test, predicted),
                      "test f1": f1_score(y_test, predicted, zero_division=0)}
    return pd.DataFrame(rows).T


def label(name):
    """Readable model name for the figures."""
    return (name.replace("_", " ").replace("knn", "KNN").replace("lda", "LDA").replace("qda", "QDA")
            .replace("adaboost", "AdaBoost"))


def plot_single_split(single, folds, models, metric, figures_dir=None):
    """Left: score of each model on repeated single splits, against its 5-fold mean.
    Right: difference between the first two models on the same split."""
    column = f"validation_{metric}"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3, 2]})
    rows = np.arange(len(models))[::-1]
    for row, name, color in zip(rows, models, MODEL_COLORS):
        scores = single.loc[single["model"] == name, column]
        left.scatter(scores, np.full(len(scores), row + 0.12), s=46, color=color, alpha=0.85, edgecolor="white",
                     linewidth=1, zorder=3, label="one 80/20 split" if row == rows[0] else None)
        fold_mean = folds.loc[folds["model"] == name, column].mean()
        left.scatter([fold_mean], [row - 0.18], s=90, marker="D", color="#4a4a48", edgecolor="white", linewidth=1.2,
                     zorder=3, label="mean of the 5 folds" if row == rows[0] else None)
    left.set_yticks(rows, [label(name) for name in models])
    left.set_ylim(rows.min() - 0.6, rows.max() + 0.6)
    left.set(xlabel=f"validation {metric.upper()}", title="One split gives one of these numbers")
    left.legend(loc="lower right", fontsize=8)

    first, second = models[0], models[1]
    by_split = single.pivot(index="split", columns="model", values=column)
    difference = by_split[first] - by_split[second]
    right.axvline(0, color="#4a4a48", linewidth=1)
    right.scatter(difference, np.zeros(len(difference)), s=46, color=MODEL_COLORS[0], alpha=0.85,
                  edgecolor="white", linewidth=1, zorder=3)
    right.set_yticks([])
    right.set(xlabel=f"{label(first)} minus {label(second)} on the same split",
              title=f"Paired difference ({int((difference > 0).sum())} of {len(difference)} splits above 0)")
    right.set_xlim(min(-0.001, difference.min() * 1.3), difference.max() * 1.3)
    for ax in (left, right):
        sns.despine(ax=ax, left=ax is right)
    fig.tight_layout()
    save_figure(fig, figures_dir, "25_single_split_vs_cv")
    return fig


def plot_validation_curves(curves, figures_dir=None):
    """One panel per (model, hyperparameter): train and validation score when this hyperparameter varies."""
    panels = list(curves.groupby(["model", "hyperparameter"], sort=False))
    columns = 4
    lines = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(lines, columns, figsize=(4 * columns, 3.2 * lines))
    axes = axes.ravel()
    for ax, ((name, hyperparameter), curve) in zip(axes, panels):
        positions = np.arange(len(curve))
        for split in ("train", "validation"):
            ax.plot(positions, curve[split], marker="o", markersize=5, linewidth=2, color=SPLIT_COLORS[split],
                    label=split)
            ax.fill_between(positions, curve[split] - curve[f"{split} std"], curve[split] + curve[f"{split} std"],
                            color=SPLIT_COLORS[split], alpha=0.15, linewidth=0)
        chosen = positions[curve["selected"].to_numpy()]
        for position in chosen:
            ax.axvline(position, color="#4a4a48", linestyle="--", linewidth=1)
        ax.set_xticks(positions, curve["value"], fontsize=8)
        ax.set_title(f"{label(name)}: {hyperparameter.replace('estimator__', 'tree ')}", fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        sns.despine(ax=ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    handles, names = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#4a4a48", linestyle="--", linewidth=1))
    names.append("selected value")
    axes[-1].legend(handles, names, loc="center", frameon=False)
    fig.suptitle("F1-score on the training folds and on the validation fold when one hyperparameter varies")
    fig.tight_layout()
    save_figure(fig, figures_dir, "26_validation_curves")
    return fig


def plot_fold_by_fold(folds, models, metric, figures_dir=None):
    """Validation score of a few models on each of the 5 folds: lines that never cross = a consistent ranking."""
    column = f"validation_{metric}"
    fig, ax = plt.subplots(figsize=(8, 4.2))
    last_fold = folds["fold"].max()
    ends = {}
    for name, color in zip(models, MODEL_COLORS):
        scores = folds[folds["model"] == name].sort_values("fold")
        ax.plot(scores["fold"], scores[column], marker="o", markersize=7, linewidth=2, color=color,
                markeredgecolor="white", label=label(name))
        ends[name] = scores[column].iloc[-1]
    # Direct labels at the end of each line, pushed apart when two lines end at almost the same score.
    low, high = ax.get_ylim()
    gap, previous = 0.06 * (high - low), -np.inf
    for name, value in sorted(ends.items(), key=lambda item: item[1]):
        position = max(value, previous + gap)
        ax.annotate(label(name), (last_fold, value), xytext=(last_fold + 0.12, position), textcoords="data",
                    va="center", fontsize=9, color="#2b2b2a")
        previous = position
    ax.set_xticks(range(1, folds["fold"].max() + 1))
    ax.set_xlim(0.7, folds["fold"].max() + 1.2)
    ax.set(xlabel="cross-validation fold", ylabel=f"validation {metric.upper()}",
           title="Validation score of the best models on each fold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncols=len(models), frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, figures_dir, "27_fold_by_fold")
    return fig


def plot_roc_curves(results, X_test, y_test, figures_dir=None):
    """ROC curve of every model on the test set."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, result in results.items():
        RocCurveDisplay.from_estimator(result["model"], X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    ax.set(title="ROC curves on the test set")
    save_figure(fig, figures_dir, "14_roc_curves")
    return fig


def plot_confusion_matrix(model, X_test, y_test, title, figures_dir=None, name="15_confusion_matrix"):
    """Confusion matrix (counts and row percentages) of one model on the test set."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = [TARGET_NAMES[0], TARGET_NAMES[1]]
    for ax, normalize in zip(axes, (None, "true")):
        ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, display_labels=labels, normalize=normalize,
                                              values_format=".0f" if normalize is None else ".1%",
                                              cmap="Blues", colorbar=False, ax=ax)
        ax.grid(False)
    axes[0].set_title("counts")
    axes[1].set_title("share of each true class")
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, figures_dir, name)
    return fig


def permutation_importance_table(model, X, y, config, scoring="f1", n_repeats=5):
    """Drop of the score when the values of one original column are shuffled.

    The model is a full pipeline, so each of the 22 original columns is shuffled before
    the feature engineering: the importance of a service includes its engineered versions.
    """
    importance = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats,
                                        random_state=config["seed"], n_jobs=config["training"]["n_jobs"])
    return pd.DataFrame({"mean drop": importance.importances_mean, "std": importance.importances_std},
                        index=X.columns).sort_values("mean drop", ascending=False)


def plot_permutation_importance(table, title, figures_dir=None, name="16_permutation_importance"):
    """Bar chart of a permutation-importance table."""
    ordered = table.sort_values("mean drop")
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(ordered) + 1.2))
    ax.barh(ordered.index, ordered["mean drop"], xerr=ordered["std"], color="#2a7ab0")
    ax.set(xlabel="drop of the F1-score when the column is shuffled", title=title)
    sns.despine(ax=ax)
    save_figure(fig, figures_dir, name)
    return fig
