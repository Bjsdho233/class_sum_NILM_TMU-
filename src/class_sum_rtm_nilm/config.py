"""冻结的 Phase 2 实验参数。"""

from __future__ import annotations

import json


CLASS_NAMES = ("fridge", "microwave", "dishwasher")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {index: name for name, index in CLASS_TO_ID.items()}
MODEL_SEEDS = (4001, 4002, 4003, 4004, 4005)

DYNAMIC_TAU = (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
DYNAMIC_DELTA = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

DEFAULT_CONFIG = {
    "simulator": {
        "duration_seconds": 900.0,
        "sample_period_seconds": 3.0,
        "anchor_guard_seconds": 30.0,
        "train_n_per_class": 50,
        "validation_groups_per_route": 10,
        "test_groups_per_route": 10,
        "train_seed": 1001,
        "validation_seed": 2001,
        "test_seed": 3001,
        "high_power_pulse": None,
    },
    "window": {
        "window_seconds": 900.0,
        "raw_samples": 300,
        "n_time_features": 60,
        "pooling": "contiguous_mean",
        "raw_samples_per_bin": 5,
        "seconds_per_bin": 15.0,
    },
    "preprocessor": {"n_bit": 4},
    "tm": {
        "number_of_clauses": 100,
        "T": 20,
        "s": 6.0,
        "platform": "CPU",
        "feature_negation": True,
        "weighted_clauses": False,
        "epochs": 10,
        "model_seeds": list(MODEL_SEEDS),
    },
}
_FROZEN_CONFIG_JSON = json.dumps(DEFAULT_CONFIG, sort_keys=True, separators=(",", ":"))


def make_config(overrides: dict | None = None) -> dict:
    """返回一份可覆盖的参数副本。"""

    config = json.loads(_FROZEN_CONFIG_JSON)
    for section, values in (overrides or {}).items():
        if isinstance(values, dict) and section in config:
            config[section].update(values)
        else:
            config[section] = values
    return config


def validate_config(config: dict, *, allow_test_overrides: bool = False) -> None:
    window = config["window"]
    simulator = config["simulator"]
    tm = config["tm"]
    raw_samples = int(window["raw_samples"])
    n_time_features = int(window["n_time_features"])
    if raw_samples % n_time_features:
        raise ValueError("raw_samples must be divisible by n_time_features")
    samples_per_bin = raw_samples // n_time_features
    if window["pooling"] != "contiguous_mean":
        raise ValueError("the frozen experiment uses contiguous mean pooling")
    if samples_per_bin != int(window["raw_samples_per_bin"]):
        raise ValueError("window and pooling configuration disagree")
    if raw_samples * float(simulator["sample_period_seconds"]) != float(
        window["window_seconds"]
    ):
        raise ValueError("window_seconds does not match raw samples")
    if samples_per_bin * float(simulator["sample_period_seconds"]) != float(
        window["seconds_per_bin"]
    ):
        raise ValueError("seconds_per_bin does not match the sample period")
    if n_time_features * int(config["preprocessor"]["n_bit"]) != 240:
        raise ValueError("the frozen experiment expects exactly 240 Boolean features")
    if not allow_test_overrides and config != json.loads(_FROZEN_CONFIG_JSON):
        raise ValueError("formal runs must use the frozen DEFAULT_CONFIG unchanged")
    if int(tm["number_of_clauses"]) <= 0 or int(tm["epochs"]) <= 0:
        raise ValueError("TM configuration must be positive")
