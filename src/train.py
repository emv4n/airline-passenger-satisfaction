"""Training logic: hyperparameter search in stratified cross-validation for each model."""

import time

import pandas as pd
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, StratifiedShuffleSplit, cross_validate,
                                     train_test_split, validation_curve)

from src.model import build_model, param_grid


def cross_validation(config):
    """Stratified K-fold splitter shared by every model, so they are compared on the same folds."""
    return StratifiedKFold(n_splits=config["training"]["cv_folds"], shuffle=True, random_state=config["seed"])


def tune_model(name, X, y, config):
    """Search the best hyperparameters of one model and refit it on the whole training set.

    Returns a dictionary with the fitted pipeline, the chosen hyperparameters, the mean
    cross-validation score of each metric and the search time.
    """
    settings = config["training"]
    folds = cross_validation(config)
    start = time.perf_counter()

    X_search, y_search = X, y
    if name == "knn" and len(X) > settings["knn_search_sample"]:
        X_search, _, y_search, _ = train_test_split(
            X, y, train_size=settings["knn_search_sample"], stratify=y, random_state=config["seed"])

    search = GridSearchCV(build_model(name, config), param_grid(name, config), cv=folds,
                          scoring=settings["metrics"], refit=settings["refit_metric"], n_jobs=settings["n_jobs"])
    search.fit(X_search, y_search)
    best_index = search.best_index_
    cv_scores = {metric: search.cv_results_[f"mean_test_{metric}"][best_index] for metric in settings["metrics"]}

    model = search.best_estimator_
    if X_search is not X:
        # Scores of the sample search are not comparable with the other models:
        # cross-validate the chosen setting on the full training set, then refit on it.
        model = build_model(name, config).set_params(**search.best_params_)
        scores = cross_validate(model, X, y, cv=folds, scoring=settings["metrics"], n_jobs=settings["n_jobs"])
        cv_scores = {metric: scores[f"test_{metric}"].mean() for metric in settings["metrics"]}
        model.fit(X, y)

    return {
        "model": model,
        "best_params": {key.removeprefix("model__"): value for key, value in search.best_params_.items()},
        "cv_scores": cv_scores,
        "seconds": time.perf_counter() - start,
    }


def fold_scores(name, params, X, y, config):
    """Train and validation scores of one model on each cross-validation fold, with given hyperparameters.

    The gap between the two shows how much the model overfits; the spread of the validation scores shows
    whether a difference between two models is larger than the fold-to-fold noise.
    Returns a DataFrame with one row per fold.
    """
    settings = config["training"]
    metric = settings["refit_metric"]
    model = selected_pipeline(name, params, config)
    scores = cross_validate(model, X, y, cv=cross_validation(config), scoring=[metric],
                            return_train_score=True, n_jobs=settings["n_jobs"])
    return pd.DataFrame({
        "model": name,
        "fold": range(1, settings["cv_folds"] + 1),
        f"train_{metric}": scores[f"train_{metric}"],
        f"validation_{metric}": scores[f"test_{metric}"],
        "fit_seconds": scores["fit_time"],
    })


def selected_pipeline(name, params, config):
    """Untrained pipeline of one model with given hyperparameters (names without the `model__` prefix)."""
    return build_model(name, config).set_params(**{f"model__{key}": value for key, value in params.items()})


def single_split_scores(selected, X, y, config, n_splits=10, validation_size=0.2):
    """Validation score of each model on several single train/validation splits, the same splits for every model.

    `selected` maps a model name to its hyperparameters. A single split gives one number; repeating it
    shows how much that number would have changed with another random split.
    Returns a DataFrame with one row per (model, split).
    """
    metric = config["training"]["refit_metric"]
    splits = StratifiedShuffleSplit(n_splits=n_splits, test_size=validation_size, random_state=config["seed"])
    rows = []
    for name, params in selected.items():
        scores = cross_validate(selected_pipeline(name, params, config), X, y, cv=splits, scoring=metric,
                                n_jobs=config["training"]["n_jobs"])
        rows += [{"model": name, "split": index + 1, f"validation_{metric}": score}
                 for index, score in enumerate(scores["test_score"])]
    return pd.DataFrame(rows)


def validation_curve_scores(name, params, hyperparameter, values, X, y, config):
    """Train and validation score of one model when a single hyperparameter varies, the others fixed.

    Low values of both scores = underfitting (bias); a train score far above the validation
    score = overfitting (variance). Returns one row per value with the mean and std over the folds.
    """
    metric = config["training"]["refit_metric"]
    fixed = {key: value for key, value in params.items() if key != hyperparameter}
    # The value in use is either a tuned hyperparameter or a fixed parameter of the configuration.
    chosen = params.get(hyperparameter, (config["models"][name].get("params") or {}).get(hyperparameter))
    train, validation = validation_curve(selected_pipeline(name, fixed, config), X, y,
                                         param_name=f"model__{hyperparameter}", param_range=values,
                                         cv=cross_validation(config), scoring=metric,
                                         n_jobs=config["training"]["n_jobs"])
    return pd.DataFrame({
        "model": name, "hyperparameter": hyperparameter, "value": [str(value) for value in values],
        "selected": [value == chosen for value in values],
        "train": train.mean(axis=1), "train std": train.std(axis=1),
        "validation": validation.mean(axis=1), "validation std": validation.std(axis=1),
    })


def train_all(X, y, config, names=None):
    """Tune every model listed in the configuration (or only `names`) and return their results."""
    results = {}
    for name in names or config["models"]:
        print(f"[train] {name} ...", flush=True)
        results[name] = tune_model(name, X, y, config)
        score = results[name]["cv_scores"][config["training"]["refit_metric"]]
        print(f"[train] {name}: CV {config['training']['refit_metric']} = {score:.4f}, "
              f"params {results[name]['best_params']}, {results[name]['seconds']:.0f} s", flush=True)
    return results
