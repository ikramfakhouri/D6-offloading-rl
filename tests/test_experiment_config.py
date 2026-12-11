import numpy as np
import pytest

from env.experiment_config import ExperimentConfig
from scripts.calibrate import EVAL_SEEDS, SCENARIOS


def test_three_scenarios_available():
    assert ExperimentConfig.available() == [
        "charge_faible",
        "charge_moyenne",
        "charge_elevee",
        "charge_tres_elevee",
    ]


def test_from_yaml_loads_values():
    cfg = ExperimentConfig.from_yaml("charge_elevee")
    assert cfg.scenario_name == "charge_elevee"
    assert cfg.arrival_rate == 10.0
    assert cfg.num_tasks == 200


def test_unknown_scenario_raises():
    with pytest.raises(ValueError):
        ExperimentConfig.from_yaml("charge_inconnue")


def test_train_and_eval_seeds_are_disjoint():
    cfg = ExperimentConfig.from_yaml("charge_faible")
    assert len(cfg.train_seeds) > 0 and len(cfg.eval_seeds) > 0
    assert not set(cfg.train_seeds) & set(cfg.eval_seeds)


def test_overlapping_seeds_raise():
    with pytest.raises(ValueError):
        ExperimentConfig("x", arrival_rate=1.0, train_seeds=(1, 2), eval_seeds=(2, 3))


def test_invalid_arrival_rate_raises():
    with pytest.raises(ValueError):
        ExperimentConfig("x", arrival_rate=0.0)


def test_invalid_num_tasks_raises():
    with pytest.raises(ValueError):
        ExperimentConfig("x", arrival_rate=1.0, num_tasks=0)


def test_make_env_applies_scenario():
    cfg = ExperimentConfig.from_yaml("charge_elevee")
    env = cfg.make_env()
    assert env.task_generator.params["arrival_rate"] == 10.0
    assert env.num_tasks == 200
    assert env.scenario == "charge_elevee"


def test_scenario_name_is_in_info():
    env = ExperimentConfig.from_yaml("charge_moyenne").make_env()
    env.reset(seed=0)
    assert env.step(0)[4]["scenario"] == "charge_moyenne"


def test_higher_load_means_faster_arrivals():
    durations = {}
    for name in ("charge_faible", "charge_elevee"):
        env = ExperimentConfig.from_yaml(name).make_env()
        env.reset(seed=0)
        tasks = env.task_generator.generate_batch(100)
        durations[name] = tasks[-1].creation_time
    assert durations["charge_elevee"] < durations["charge_faible"]


def missed_rate(name, action, seed=100):
    env = ExperimentConfig.from_yaml(name).make_env()
    env.reset(seed=seed)
    missed, done = 0, False
    while not done:
        _, _, done, _, info = env.step(action)
        missed += info["deadline_missed"]
    return missed / env.num_tasks


def test_higher_load_means_more_missed_deadlines():
    assert missed_rate("charge_elevee", action=2) > missed_rate("charge_faible", action=2)


def test_same_scenario_same_seed_same_results():
    def rewards():
        env = ExperimentConfig.from_yaml("charge_elevee").make_env()
        env.reset(seed=101)
        return [env.step(i % 3)[1] for i in range(40)]
    assert rewards() == rewards()


def test_episode_length_matches_config():
    cfg = ExperimentConfig("court", arrival_rate=2.0, num_tasks=7)
    env = cfg.make_env()
    env.reset(seed=0)
    steps, done = 0, False
    while not done:
        _, _, done, _, _ = env.step(0)
        steps += 1
    assert steps == 7


def test_scenarios_match_calibration_script():
    """Une seule source de vérité : scripts/calibrate.py doit utiliser les mêmes valeurs."""
    for name, rate in SCENARIOS.items():
        assert ExperimentConfig.from_yaml(name).arrival_rate == rate
    assert tuple(EVAL_SEEDS) == ExperimentConfig.from_yaml("charge_faible").eval_seeds