"""独立二分类 TMU 的训练和原始分数接口。"""

from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
from tmu.models.classification.vanilla_classifier import TMClassifier


class TMUBinaryDetectorAdapter:
    """单个 absent/present 二分类 TM。"""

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
        self.number_of_clauses = int(tm_config["number_of_clauses"])
        if self.n_features <= 0:
            raise ValueError("n_features must be positive")
        if self.number_of_clauses <= 0 or self.number_of_clauses % 2:
            raise ValueError("number_of_clauses must be a positive even integer")
        if bool(tm_config["weighted_clauses"]):
            raise ValueError("the binary experiment requires unweighted clauses")

        self.raw_score_limit = self.number_of_clauses // 2
        self.model = model_factory(
            number_of_clauses=self.number_of_clauses,
            T=int(tm_config["T"]),
            s=float(tm_config["s"]),
            platform=str(tm_config["platform"]),
            feature_negation=bool(tm_config["feature_negation"]),
            weighted_clauses=False,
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
            raise TypeError("TMU binary labels must be a NumPy uint32 array")
        if y.shape != (n_rows,):
            raise ValueError("TMU binary labels must be one-dimensional and aligned")
        if not np.array_equal(np.unique(y), np.asarray([0, 1], dtype=np.uint32)):
            raise ValueError("TMU binary labels must contain both class 0 and class 1")
        return y

    def _validate_model_classes(self, model: object) -> None:
        if int(getattr(model, "number_of_classes", -1)) != 2:
            raise RuntimeError("TMU did not initialize exactly two classes")
        weight_banks = getattr(model, "weight_banks", None)
        if weight_banks is not None and hasattr(weight_banks, "classes"):
            if list(weight_banks.classes()) != [0, 1]:
                raise RuntimeError("TMU binary class order must be [0, 1]")

    def _predict_model(
        self, model: object, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        prediction, class_sums = model.predict(
            X,
            clip_class_sum=False,
            return_class_sums=True,
        )
        prediction = np.asarray(prediction)
        class_sums = np.asarray(class_sums)
        if prediction.shape != (len(X),) or class_sums.shape != (len(X), 2):
            raise RuntimeError("TMU returned unexpected binary output shapes")
        if not np.issubdtype(class_sums.dtype, np.signedinteger):
            raise RuntimeError("TMU raw class sums must be signed integers")
        class_sums = class_sums.astype(np.int32, copy=False)
        if class_sums.size and (
            int(class_sums.min()) < -self.raw_score_limit
            or int(class_sums.max()) > self.raw_score_limit
        ):
            raise RuntimeError("TMU raw class sums exceed the theoretical range")
        native = np.argmax(class_sums, axis=1).astype(np.uint32)
        if not np.array_equal(prediction, native):
            raise RuntimeError("TMU native prediction does not match class-sum argmax")
        return native, class_sums

    def predict_raw(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 native prediction 和 [absent, present] raw sums。"""

        X = self._validate_X(X)
        return self._predict_model(self.model, X)

    def predict_scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        native, raw = self.predict_raw(X)
        absent = raw[:, 0]
        present = raw[:, 1]
        return {
            "native_prediction": native,
            "raw_class_sums": raw,
            "S_absent": absent,
            "S_present": present,
            "margin": (present - absent).astype(np.int32, copy=False),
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
            self._validate_model_classes(self.model)
            prediction, _ = self.predict_raw(X)
            history.append(
                {
                    "epoch": epoch,
                    "train_accuracy": float(np.mean(prediction == y)),
                    "seconds": time.perf_counter() - started,
                }
            )
        return history

    @staticmethod
    def _clear_encoder_caches(model: object) -> None:
        # TMU pickle 会保留 hash，但不会保留 encoded_data。
        for name in ("train_encoder_cache", "test_encoder_cache"):
            cache = getattr(model, name, None)
            if cache is not None:
                cache.array_hash = None
                cache.encoded_data = None

    def save_model(
        self, path: Path, check_sets: Mapping[str, np.ndarray]
    ) -> dict:
        if set(check_sets) != {"validation", "test"}:
            raise ValueError("check_sets must contain complete validation and test arrays")

        checked = {
            name: self.predict_raw(self._validate_X(X))
            for name, X in check_sets.items()
        }
        self._clear_encoder_caches(self.model)
        path = Path(path)
        with path.open("wb") as handle:
            pickle.dump(self.model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with path.open("rb") as handle:
            restored = pickle.load(handle)
        self._validate_model_classes(restored)

        reload_checks = {}
        # 先重放保存前最后一组输入，覆盖 TMU 的同 hash 风险。
        for name in reversed(tuple(check_sets)):
            X = self._validate_X(check_sets[name])
            actual_prediction, actual_raw = self._predict_model(restored, X)
            expected_prediction, expected_raw = checked[name]
            if not np.array_equal(actual_prediction, expected_prediction):
                raise RuntimeError(f"reloaded TMU changed {name} native predictions")
            if not np.array_equal(actual_raw, expected_raw):
                raise RuntimeError(f"reloaded TMU changed {name} raw class sums")
            reload_checks[name] = {
                "rows": len(X),
                "native_prediction_equal": True,
                "raw_class_sums_equal": True,
            }

        return {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "reload_raw_class_sums_equal": True,
            "reload_checks": reload_checks,
        }
