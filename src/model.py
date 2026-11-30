"""Model definitions: the classifiers of the course, their hyperparameter grids and two reference rules."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor

# Histogram-based gradient boosting: the gradient boosting of the course, with features binned
# into 255 values so that it trains in seconds on 100,000 rows.
MODEL_CLASSES = {
    "logistic_regression": LogisticRegression,
    "knn": KNeighborsClassifier,
    "lda": LinearDiscriminantAnalysis,
    "qda": QuadraticDiscriminantAnalysis,
    "decision_tree": DecisionTreeClassifier,
    "bagging": BaggingClassifier,
    "random_forest": RandomForestClassifier,
    "adaboost": AdaBoostClassifier,
    "gradient_boosting": HistGradientBoostingClassifier,
}
RANDOMIZED_MODELS = {"decision_tree", "bagging", "random_forest", "adaboost", "gradient_boosting"}


def build_classifier(name, config, params=None):
    """Classifier of one model with its fixed parameters from the configuration (no preprocessing)."""
    if name == "stacking":
        return build_stacking(config)
    params = dict(config["models"][name].get("params") or {}) | dict(params or {})
    if name in RANDOMIZED_MODELS:
        params["random_state"] = config["seed"]
    if name in {"bagging", "adaboost"}:
        # Both ensembles combine decision trees, as in the course; their depth is set by the grid.
        params["estimator"] = DecisionTreeClassifier(random_state=config["seed"])
    return MODEL_CLASSES[name](**params)


def build_stacking(config):
    """Stacked generalization: a logistic regression learns how to combine the probabilities of the base models.

    The base models keep the hyperparameters chosen for them by their own grid search. The combiner is
    trained on out-of-fold predictions (inner cross-validation), never on in-sample predictions.
    """
    settings = config["models"]["stacking"]
    bases = [(name, build_classifier(name, config, params)) for name, params in settings["bases"].items()]
    return StackingClassifier(bases, final_estimator=LogisticRegression(max_iter=2000), **settings.get("params", {}))


def build_model(name, config):
    """Pipeline = preprocessing + classifier with its fixed parameters from the configuration."""
    return Pipeline([("preprocess", build_preprocessor(config)), ("model", build_classifier(name, config))])


def param_grid(name, config):
    """Hyperparameter search space of a model, with the `model__` prefix used by the pipeline."""
    return {f"model__{key}": values for key, values in (config["models"][name].get("grid") or {}).items()}


class RuleClassifier(ClassifierMixin, BaseEstimator):
    """Reference rule on one raw column: predict "satisfied" when the column equals `value` or is at least `minimum`.

    Nothing is learned from the data: it gives the score that a single question already reaches,
    to put the scores of the trained models in perspective.
    """

    def __init__(self, column, value=None, minimum=None):
        self.column = column
        self.value = value
        self.minimum = minimum

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        values = X[self.column]
        satisfied = values == self.value if self.minimum is None else values >= self.minimum
        return satisfied.to_numpy().astype(int)

    def predict_proba(self, X):
        predicted = self.predict(X)
        return np.column_stack([1 - predicted, predicted])
