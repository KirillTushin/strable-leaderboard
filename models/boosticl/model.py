"""BoostICL (Bar-Ilan University) with its default settings. Its head's weights ship inside the package.

Classification only. The package defaults: one bag of oblivious trees boosted on the GPU, then a frozen
0.4M-parameter head that corrects the trees from the training rows sharing a query's leaves. A binary target
stops its boosting (at most 768 rounds) on the log loss of validation rows: the board's validation split, not
the package's own 10% of the training rows; the trees are grown on the other training rows. A multiclass target
runs its 64 rounds per class without early stopping and reads no validation rows, so it fits on every training row.
"""

import numpy as np
from boosticl import BoostICLClassifier

from strable_leaderboard.model import StrableModel


class Model(StrableModel):
    end_to_end = False

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.model_ = BoostICLClassifier(device=self.device, n_jobs=self.n_jobs, random_state=self.seed)
        if self.task == "binary":
            fit_idx, val_idx = self.validation_split(y)
            self.model_.fit(X.iloc[fit_idx], y[fit_idx], X_val=X.iloc[val_idx], y_val=y[val_idx], classes=self.classes_)
        else:
            self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)  # columns in the order of classes_
