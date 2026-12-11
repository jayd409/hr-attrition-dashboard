import numpy as np
import pandas as pd

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def train(X, y, lr=0.05, epochs=2000, balanced=True):
    """Train logistic regression from scratch.

    Leavers are the minority class, so by default both classes get equal total
    weight; without it the model learns to predict "stays" for everyone.
    """
    Xb = np.column_stack([np.ones(len(X)), X])
    theta = np.zeros(Xb.shape[1])
    pos = y.mean()
    sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)) if balanced else np.ones(len(y))

    for _ in range(epochs):
        h = sigmoid(Xb @ theta)
        theta -= lr * Xb.T @ (sw * (h - y)) / len(y)

    return theta

def predict(X, theta):
    """Predict probability of attrition."""
    Xb = np.column_stack([np.ones(len(X)), X])
    return sigmoid(Xb @ theta)

def feature_importance(theta, names):
    """Return absolute coefficients as feature importance."""
    return pd.Series(np.abs(theta[1:]), index=names).sort_values(ascending=False)

def accuracy(y_true, y_pred):
    """Calculate classification accuracy."""
    y_binary = (y_pred >= 0.5).astype(int)
    return np.mean(y_true == y_binary)


def auc(y, p):
    """ROC AUC via the rank (Mann-Whitney) formulation."""
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    n_pos = y.sum(); n_neg = len(y) - n_pos
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def precision_recall(y_true, y_pred, threshold=0.5):
    flag = y_pred >= threshold
    tp = np.sum(flag & (y_true == 1))
    precision = tp / flag.sum() if flag.sum() else 0.0
    recall = tp / (y_true == 1).sum()
    return precision, recall
