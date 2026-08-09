"""标准三分类 TMU 和原始 class sum 推理。"""

from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path
from typing import Callable

import numpy as np
from tmu.models.classification.vanilla_classifier import TMClassifier

from .config import CLASS_NAMES


class TMUThreeClassAdapter:
    """单个三分类 TMU。"""

    def __init__(
        self,
        tm_config: dict,
        seed: int,
        *,
        model_factory: Callable[..., object] = TMClassifier,
    ) -> None:
        self.tm_config = dict(tm_config)
        self.seed = int(seed)
        self.n_features = int(tm_config.get("n_features", 240))
        if self.n_features <= 0:
            raise ValueError("n_features must be positive")
        self.model = model_factory(
            number_of_clauses=int(tm_config["number_of_clauses"]),
            T=int(tm_config["T"]),
            s=float(tm_config["s"]),
            platform=str(tm_config["platform"]),
            feature_negation=bool(tm_config["feature_negation"]),
            weighted_clauses=bool(tm_config["weighted_clauses"]),
            seed=self.seed,
        )

    def _validate_X(self, X: np.ndarray) -> np.ndarray:
        if not isinstance(X, np.ndarray) or X.dtype != np.uint32:
            raise TypeError("TMU X must be a NumPy uint32 array")
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"TMU X must have shape (N, {self.n_features})")
        if not X.flags.c_contiguous:
            raise ValueError("TMU X must be C-contiguous")
        if not np.isin(X, (0, 1)).all():
            raise ValueError("TMU X must contain Boolean 0/1 features")
        return X

    @staticmethod
    def _validate_y(y: np.ndarray, n_rows: int) -> np.ndarray:
        if not isinstance(y, np.ndarray) or y.dtype != np.uint32:
            raise TypeError("TMU class labels must be a NumPy uint32 array")
        if y.shape != (n_rows,):
            raise ValueError("TMU class labels must be one-dimensional and aligned")
        if not np.isin(y, np.arange(len(CLASS_NAMES), dtype=np.uint32)).all():
            raise ValueError("TMU training labels must be class ids 0, 1, or 2")
        if not np.array_equal(
            np.unique(y), np.arange(len(CLASS_NAMES), dtype=np.uint32)
        ):
            raise ValueError("TMU training labels must contain all three classes")
        return y

    def predict_raw(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = self._validate_X(X)
        prediction, class_sums = self.model.predict(
            X,
            clip_class_sum=False,
            return_class_sums=True,
        )
        prediction = np.asarray(prediction, dtype=np.uint32)
        class_sums = np.asarray(class_sums)
        expected = (len(X), len(CLASS_NAMES))
        if prediction.shape != (len(X),) or class_sums.shape != expected:
            raise RuntimeError("TMU returned unexpected prediction/class-sum shapes")
        if not np.issubdtype(class_sums.dtype, np.signedinteger):
            raise RuntimeError("TMU raw class sums must be signed integers")
        return prediction, class_sums.astype(np.int32, copy=False)

    def save_model(self, path: Path, X_check: np.ndarray) -> dict:
        X_check = self._validate_X(X_check)
        _, expected = self.predict_raw(X_check)
        for name in ("train_encoder_cache", "test_encoder_cache"):
            cache = getattr(self.model, name, None)
            if cache is not None:
                cache.array_hash = None
                cache.encoded_data = None
        path = Path(path)
        with path.open("wb") as handle:
            pickle.dump(self.model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with path.open("rb") as handle:
            restored = pickle.load(handle)
        _, actual = restored.predict(
            X_check,
            clip_class_sum=False,
            return_class_sums=True,
        )
        actual = np.asarray(actual, dtype=np.int32)
        if not np.array_equal(actual, expected):
            raise RuntimeError("saved TMU model changed raw class sums after reload")
        return {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "reload_raw_class_sums_equal": True,
        }

    def fit_epochs(
        self, X: np.ndarray, y: np.ndarray, epochs: int | None = None
    ) -> list[dict]:
        X = self._validate_X(X)
        y = self._validate_y(y, len(X))
        epochs = int(self.tm_config["epochs"] if epochs is None else epochs)
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        history = []
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            self.model.fit(X, y, shuffle=True)
            if epoch == 1 and hasattr(self.model, "number_of_classes"):
                if int(self.model.number_of_classes) != len(CLASS_NAMES):
                    raise RuntimeError("TMU did not initialize exactly three classes")
            prediction, _ = self.predict_raw(X)
            history.append(
                {
                    "epoch": epoch,
                    "train_accuracy": float(np.mean(prediction == y)),
                    "seconds": time.perf_counter() - started,
                }
            )
        return history
