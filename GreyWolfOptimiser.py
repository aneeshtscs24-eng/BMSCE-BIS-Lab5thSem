import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
X, y = load_breast_cancer(return_X_y=True)
n_features = X.shape[1]
def fitness(mask):
    if np.sum(mask) == 0:
        return 1.0
    clf = KNeighborsClassifier(n_neighbors=5)
    acc = cross_val_score(clf, X[:, mask == 1], y, cv=3).mean()
    return 0.9 * (1 - acc) + 0.1 * (np.sum(mask) / n_features)
n_wolves, max_iter = 10, 15
wolves = np.random.rand(n_wolves, n_features)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

for t in range(max_iter):
    binary_wolves = (np.random.rand(n_wolves, n_features) < sigmoid(wolves - 0.5)).astype(int)
    scores = np.array([fitness(w) for w in binary_wolves])
    idx = np.argsort(scores)
    alpha, beta, delta = wolves[idx[0]].copy(), wolves[idx[1]].copy(), wolves[idx[2]].copy()
    a = 2 * (1 - t / max_iter)
    for i in range(n_wolves):
        for j in range(n_features):
            r1, r2 = np.random.rand(3), np.random.rand(3)
            A = 2 * a * r1 - a
            C = 2 * r2
            leaders = [alpha[j], beta[j], delta[j]]
            X_next = [leaders[k] - A[k] * abs(C[k] * leaders[k] - wolves[i, j]) for k in range(3)]
            wolves[i, j] = np.clip(np.mean(X_next), 0, 1)
best_mask = (sigmoid(alpha - 0.5) > 0.5).astype(int)
best_acc = cross_val_score(KNeighborsClassifier(n_neighbors=5), X[:, best_mask == 1], y, cv=3).mean()
print(f"Selected {np.sum(best_mask)}/{n_features} features")
print("Feature mask:", best_mask)
print(f"CV Accuracy: {best_acc:.4f}")