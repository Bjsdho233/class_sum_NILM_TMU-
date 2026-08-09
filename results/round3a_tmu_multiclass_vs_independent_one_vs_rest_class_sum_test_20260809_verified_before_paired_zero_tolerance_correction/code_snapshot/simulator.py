"""
生成 NILM Phase 1 使用的原始连续功率 trace。

三个设备由简化状态机生成，background 独立生成，再按 active set 构造 aggregate。
Validation 和 test 使用 counterfactual groups，共享 background 和设备波形，便于比较
isolated、pair、triple 场景。输出只包含连续信号、stage、双 mask 和必要 metadata，
不处理窗口、Booleanization 或 TM。

主要入口：generate_train_traces、generate_eval_traces。
"""

import math

import numpy as np


APPLIANCES = ("fridge", "microwave", "dishwasher")

COUNTERFACTUAL_ROUTES = (
    ("fridge", "microwave"),
    ("fridge", "dishwasher"),
    ("microwave", "fridge"),
    ("microwave", "dishwasher"),
    ("dishwasher", "fridge"),
    ("dishwasher", "microwave"),
)

PROFILES = {
    "train": {
        "profile_id": "train_basic",
        "power_scale": 1.00,
        "duration_scale": 1.00,
        "background_w": 180.0,
        "drift_w": 18.0,
        "noise_w": 4.0,
    },
    "validation": {
        "profile_id": "validation_basic",
        "power_scale": 1.03,
        "duration_scale": 1.02,
        "background_w": 205.0,
        "drift_w": 20.0,
        "noise_w": 5.0,
    },
    "test": {
        "profile_id": "test_basic",
        "power_scale": 0.97,
        "duration_scale": 0.98,
        "background_w": 195.0,
        "drift_w": 22.0,
        "noise_w": 6.0,
    },
}

SPLIT_CODES = {"train": 11, "validation": 23, "test": 37}

SESSION_STAGES = {
    "fridge": {"startup", "run"},
    "microwave": {"startup", "heating", "duty_off", "cooldown"},
    "dishwasher": {"fill", "wash", "heat", "pause", "rinse", "dry"},
}

ELECTRICAL_STAGES = {
    "fridge": {"startup", "run"},
    "microwave": {"heating"},
    "dishwasher": {"wash", "heat", "rinse", "dry"},
}

EPISODES = {
    "fridge": {
        "stable_index": 1,
        "standby_w": 5.0,
        "stages": (
            ("startup", 6.0, 320.0),
            ("run", 180.0, 120.0),
        ),
    },
    "microwave": {
        "stable_index": 1,
        "standby_w": 3.0,
        "stages": (
            ("startup", 9.0, 45.0),
            ("heating", 120.0, 1150.0),
            ("duty_off", 30.0, 28.0),
            ("heating", 90.0, 1120.0),
            ("cooldown", 30.0, 24.0),
        ),
    },
    "dishwasher": {
        "stable_index": 2,
        "standby_w": 1.0,
        "stages": (
            ("fill", 30.0, 12.0),
            ("wash", 90.0, 180.0),
            ("heat", 210.0, 1750.0),
            ("pause", 30.0, 3.0),
            ("rinse", 90.0, 150.0),
            ("dry", 90.0, 650.0),
        ),
    },
}


def _ar_noise(n_samples, rng, sigma, rho=0.95):
    noise = np.empty(n_samples, dtype=np.float64)
    noise[0] = rng.normal(0.0, sigma)
    innovation = sigma * math.sqrt(1.0 - rho * rho)
    for i in range(1, n_samples):
        noise[i] = rho * noise[i - 1] + rng.normal(0.0, innovation)
    return noise


def _simulation_shape(duration_seconds, sample_period_seconds, anchor_guard_seconds):
    if duration_seconds <= 0 or sample_period_seconds <= 0:
        raise ValueError("duration_seconds and sample_period_seconds must be positive")
    if anchor_guard_seconds < 0:
        raise ValueError("anchor_guard_seconds must be non-negative")

    n_samples = int(round(duration_seconds / sample_period_seconds))
    guard_samples = int(math.ceil(anchor_guard_seconds / sample_period_seconds))
    if n_samples < 3:
        raise ValueError("duration_seconds is too short")
    return n_samples, n_samples // 2, guard_samples


def _background(n_samples, sample_period_seconds, profile, rng, high_power_pulse):
    x = np.linspace(0.0, 1.0, n_samples)
    base = profile["background_w"] * rng.uniform(0.9, 1.1)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    drift = profile["drift_w"] * (x - 0.5)
    drift += 0.4 * profile["drift_w"] * np.sin(math.pi * x + phase)
    background = base + drift + _ar_noise(n_samples, rng, profile["noise_w"])
    background = np.maximum(background, 1.0)

    # 首轮只保留一个通用高功率脉冲入口
    if high_power_pulse is not None:
        start_seconds, pulse_seconds, power_w = map(float, high_power_pulse)
        start = int(math.floor(start_seconds / sample_period_seconds))
        length = int(math.ceil(pulse_seconds / sample_period_seconds))
        end = start + length
        if start < 0 or length < 1 or end > n_samples or power_w < 0:
            raise ValueError("invalid high_power_pulse")
        background[start:end] += power_w

    return background


def _stage_power(stage, n_samples, level_w, profile, rng):
    level = level_w * profile["power_scale"] * rng.uniform(0.96, 1.04)
    values = np.full(n_samples, level, dtype=np.float64)
    if stage == "startup":
        values += np.linspace(0.5 * level, 0.0, n_samples)
    elif stage in {"run", "heating", "wash", "heat", "rinse", "dry"}:
        values += 0.015 * level * np.sin(np.linspace(0.0, 2.0 * math.pi, n_samples))

    sigma = max(0.1, 0.008 * level)
    values += _ar_noise(n_samples, rng, sigma, rho=0.75)
    return np.maximum(values, 0.05)


def _device_waveform(
    appliance, n_samples, anchor, guard_samples, sample_period_seconds, profile, rng
):
    episode = EPISODES[appliance]
    standby_level = episode["standby_w"] * profile["power_scale"] * rng.uniform(0.9, 1.1)
    standby = standby_level + _ar_noise(n_samples, rng, max(0.03, 0.03 * standby_level))
    standby = np.maximum(standby, 0.05)

    stages = episode["stages"]
    lengths = []
    for _, duration, _ in stages:
        scale = profile["duration_scale"] * rng.uniform(0.96, 1.04)
        lengths.append(max(1, int(round(duration * scale / sample_period_seconds))))

    stable_index = episode["stable_index"]
    lengths[stable_index] = max(lengths[stable_index], 2 * guard_samples + 3)
    start = anchor - sum(lengths[:stable_index]) - lengths[stable_index] // 2
    end = start + sum(lengths)
    if start < 1 or end >= n_samples:
        raise ValueError("duration_seconds is too short for the basic device episodes")

    power = standby.copy()
    stage_values = np.full(n_samples, "standby", dtype="<U12")
    cursor = start
    for (stage, _, level_w), length in zip(stages, lengths):
        stage_values[cursor:cursor + length] = stage
        power[cursor:cursor + length] = _stage_power(stage, length, level_w, profile, rng)
        cursor += length

    return standby, power, stage_values


def _stage_masks(device_stage):
    # mask 直接由 stage 生成，不从功率阈值反推
    session_mask = np.zeros(device_stage.shape, dtype=bool)
    electrical_mask = np.zeros(device_stage.shape, dtype=bool)
    for i, appliance in enumerate(APPLIANCES):
        session_mask[:, i] = np.isin(device_stage[:, i], tuple(SESSION_STAGES[appliance]))
        electrical_mask[:, i] = np.isin(device_stage[:, i], tuple(ELECTRICAL_STAGES[appliance]))
    return session_mask, electrical_mask


def _ordered_active_set(active_set):
    active_set = set(active_set)
    unknown = active_set.difference(APPLIANCES)
    if unknown:
        raise ValueError(f"unknown appliances: {sorted(unknown)}")
    return tuple(appliance for appliance in APPLIANCES if appliance in active_set)


def _generate_components(
    split,
    seed,
    group_index,
    duration_seconds,
    sample_period_seconds,
    anchor_guard_seconds,
    high_power_pulse,
):
    n_samples, anchor, guard_samples = _simulation_shape(
        duration_seconds, sample_period_seconds, anchor_guard_seconds
    )
    profile = PROFILES[split]
    # 同组只生成一次 background 和设备波形
    seed_sequence = np.random.SeedSequence([int(seed), SPLIT_CODES[split], int(group_index)])
    child_seeds = seed_sequence.spawn(1 + len(APPLIANCES))
    group_fingerprint = int(seed_sequence.generate_state(1, dtype=np.uint32)[0])

    background = _background(
        n_samples,
        sample_period_seconds,
        profile,
        np.random.default_rng(child_seeds[0]),
        high_power_pulse,
    )

    standby = {}
    power = {}
    stage = {}
    for i, appliance in enumerate(APPLIANCES):
        standby[appliance], power[appliance], stage[appliance] = _device_waveform(
            appliance,
            n_samples,
            anchor,
            guard_samples,
            sample_period_seconds,
            profile,
            np.random.default_rng(child_seeds[i + 1]),
        )

    group_id = f"{split}-g{group_index}-s{group_fingerprint}"
    return {
        "n_samples": n_samples,
        "anchor": anchor,
        "guard_samples": guard_samples,
        "profile_id": profile["profile_id"],
        "seed": int(seed),
        "group_index": int(group_index),
        "group_id": group_id,
        "episode_ids": {
            appliance: f"{group_id}:{appliance}" for appliance in APPLIANCES
        },
        "background": background,
        "standby": standby,
        "power": power,
        "stage": stage,
        "high_power_pulse": high_power_pulse,
    }


def _compose_trace(
    split,
    components,
    active_set,
    sample_period_seconds,
    focus_appliance,
    overlap_appliance,
    variant,
):
    active_set = _ordered_active_set(active_set)
    n_samples = components["n_samples"]
    device_power = np.empty((n_samples, len(APPLIANCES)), dtype=np.float64)
    device_stage = np.full((n_samples, len(APPLIANCES)), "standby", dtype="<U12")

    for i, appliance in enumerate(APPLIANCES):
        if appliance in active_set:
            device_power[:, i] = components["power"][appliance]
            device_stage[:, i] = components["stage"][appliance]
        else:
            device_power[:, i] = components["standby"][appliance]

    session_mask, electrical_mask = _stage_masks(device_stage)
    anchor = components["anchor"]
    actual_active_set = tuple(
        appliance for i, appliance in enumerate(APPLIANCES) if electrical_mask[anchor, i]
    )
    # 调度完成后再用真实 electrical mask 复核
    if actual_active_set != active_set:
        raise RuntimeError("scheduled active set does not match the generated masks")

    guard = components["guard_samples"]
    for i in range(anchor - guard, anchor + guard + 1):
        current = tuple(
            appliance for j, appliance in enumerate(APPLIANCES) if electrical_mask[i, j]
        )
        if current != active_set:
            raise RuntimeError("active set changed inside the anchor guard")

    background = components["background"].copy()
    aggregate = background + np.sum(device_power, axis=1)

    # time_s 只是从零开始的采样索引，不带日历信息
    time_s = np.arange(n_samples, dtype=np.float64) * sample_period_seconds
    metadata = {
        "split": split,
        "seed": components["seed"],
        "group_index": components["group_index"],
        "profile_id": components["profile_id"],
        "episode_ids": components["episode_ids"].copy(),
        "device_names": APPLIANCES,
        "sample_period_seconds": float(sample_period_seconds),
        "duration_seconds": float(n_samples * sample_period_seconds),
        "sample_period_source": "MVP provisional; REDD source pending confirmation",
        "sample_period_confirmed": False,
        "anchor_index": anchor,
        "guard_samples": guard,
        "anchor_guard_seconds": float(guard * sample_period_seconds),
        "counterfactual_group_id": components["group_id"],
        "focus_appliance": focus_appliance,
        "overlap_appliance": overlap_appliance,
        "variant": variant,
        "scheduled_active_set": active_set,
        "active_set": actual_active_set,
        "k": len(actual_active_set),
        "high_power_pulse": components["high_power_pulse"],
    }
    return {
        "time_s": time_s,
        "device_power_w": device_power,
        "device_stage": device_stage,
        "session_active_mask": session_mask,
        "electrical_active_mask": electrical_mask,
        "background_power_w": background,
        "aggregate_power_w": aggregate,
        "metadata": metadata,
    }


def generate_train_traces(
    n_per_class=1,
    *,
    seed=0,
    duration_seconds=900.0,
    sample_period_seconds=3.0,
    anchor_guard_seconds=30.0,
):
    if n_per_class < 1:
        raise ValueError("n_per_class must be positive")

    traces = []
    group_index = 0
    for _ in range(n_per_class):
        for appliance in APPLIANCES:
            components = _generate_components(
                "train",
                seed,
                group_index,
                duration_seconds,
                sample_period_seconds,
                anchor_guard_seconds,
                None,
            )
            traces.append(
                _compose_trace(
                    "train",
                    components,
                    (appliance,),
                    sample_period_seconds,
                    appliance,
                    None,
                    "isolated",
                )
            )
            group_index += 1
    return traces


def generate_eval_traces(
    split,
    groups_per_route=1,
    *,
    seed=0,
    duration_seconds=900.0,
    sample_period_seconds=3.0,
    anchor_guard_seconds=30.0,
    high_power_pulse=None,
):
    if split not in {"validation", "test"}:
        raise ValueError("split must be validation or test")
    if groups_per_route < 1:
        raise ValueError("groups_per_route must be positive")

    traces = []
    group_index = 0
    for _ in range(groups_per_route):
        for focus, partner in COUNTERFACTUAL_ROUTES:
            components = _generate_components(
                split,
                seed,
                group_index,
                duration_seconds,
                sample_period_seconds,
                anchor_guard_seconds,
                high_power_pulse,
            )
            pair = _ordered_active_set((focus, partner))
            variants = (
                ("background", ()),
                ("isolated", (focus,)),
                ("pair", pair),
                ("triple", APPLIANCES),
            )
            for variant, active_set in variants:
                traces.append(
                    _compose_trace(
                        split,
                        components,
                        active_set,
                        sample_period_seconds,
                        focus,
                        partner,
                        variant,
                    )
                )
            group_index += 1
    return traces
