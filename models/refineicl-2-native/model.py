"""RefineICL-2 (inclusionAI), native model, the checkpoints loaded from weights_dir.

thinking=False is the one setting that differs from the package's defaults, chosen by the board's
maintainer: the default Thinking System makes its own splits of the training rows. Everything else is
the package's default: 8 internal estimators, float16 (classification) or bfloat16 (regression)
autocast on GPU.
"""

from pathlib import Path

from refineicl import RefineICLClassifier, RefineICLRegressor

from strable_leaderboard.model import StrableModel


class Model(StrableModel):
    end_to_end = False

    def fit(self, X, y):
        regression = self.task == "regression"
        kind = RefineICLRegressor if regression else RefineICLClassifier
        # model_dir: the pinned checkpoint, instead of the package's own folder or the Hub.
        path = Path(self.weights_dir) / "weights" / ("regression" if regression else "classification")
        self.model_ = kind(thinking=False, device=self.device, random_state=self.seed, model_dir=path)
        self.model_.fit(X, y)
        if not regression:
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
