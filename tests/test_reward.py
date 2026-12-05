from pathlib import Path

import pytest

from env.common import NodeType, Result
from env.environment import EdgeCloudEnvironment
from env.reward import RewardCalculator
from env.task import Task

CONFIG = Path(__file__).parent.parent / "configs" / "reward.yaml"


def make_task(deadline=1.0, priority=1):
    return Task.generate(task_id=0, data_size=1.0, cpu_cycles=1.0,
                         deadline=deadline, priority=priority)


def make_result(delay=0.5, energy=1.0, missed=False):
    return Result(node_id=0, node_type=NodeType.LOCAL, delay=delay,
                  compute_time=delay, transfer_time=0.0, energy=energy,
                  deadline_missed=missed)


def calc(**kwargs):
    base = dict(latency_weight=1.0, energy_weight=1.0, deadline_penalty=2.0,
                latency_cap=3.0, energy_ref=2.0, priority_scaling=True)
    base.update(kwargs)
    return RewardCalculator(**base)


def test_reward_is_negative_cost_when_deadline_met():
    # latence 0.5/1.0 = 0.5 ; énergie 1.0/2.0 = 0.5 ; pas de pénalité
    assert calc().reward(make_result(), make_task()) == pytest.approx(-1.0)


def test_cost_has_no_penalty():
    r = make_result(delay=2.0, energy=1.0, missed=True)
    assert calc().cost(r, make_task()) == pytest.approx(2.0 + 0.5)


def test_penalty_when_deadline_missed():
    r = make_result(delay=2.0, energy=0.0, missed=True)
    # latence 2.0 + pénalité 2.0 * priorité 1
    assert calc().reward(r, make_task()) == pytest.approx(-4.0)


def test_penalty_grows_with_priority():
    r = make_result(delay=2.0, energy=0.0, missed=True)
    low = calc().reward(r, make_task(priority=1))
    high = calc().reward(r, make_task(priority=3))
    assert high < low


def test_priority_scaling_can_be_disabled():
    r = make_result(delay=2.0, energy=0.0, missed=True)
    c = calc(priority_scaling=False)
    assert c.reward(r, make_task(priority=3)) == c.reward(r, make_task(priority=1))


def test_latency_term_is_capped():
    r = make_result(delay=500.0, energy=0.0, missed=True)
    assert calc().terms(r, make_task())["latency"] == pytest.approx(3.0)


def test_faster_is_better():
    task = make_task()
    assert calc().reward(make_result(delay=0.2), task) > calc().reward(make_result(delay=0.8), task)


def test_less_energy_is_better():
    task = make_task()
    assert calc().reward(make_result(energy=0.1), task) > calc().reward(make_result(energy=1.5), task)


def test_meeting_deadline_is_better_than_missing_it():
    task = make_task()
    ok = calc().reward(make_result(delay=0.9, missed=False), task)
    late = calc().reward(make_result(delay=1.1, missed=True), task)
    assert ok > late


def test_weights_change_the_balance():
    r = make_result(delay=0.5, energy=1.0)
    only_latency = calc(energy_weight=0.0).reward(r, make_task())
    assert only_latency == pytest.approx(-0.5)


def test_from_yaml():
    c = RewardCalculator.from_yaml(str(CONFIG))
    assert c.version == "v3"
    assert c.latency_weight > 0 and c.energy_weight > 0 and c.deadline_penalty > 0


def test_environment_uses_reward_calculator():
    env = EdgeCloudEnvironment(num_tasks=5)
    env.reset(seed=0)
    task = env.current_task
    _, reward, _, _, info = env.step(0)
    expected = env.reward_calculator.reward(env._last_result, task)
    assert reward == pytest.approx(expected)
    assert info["reward"] == pytest.approx(expected)


def test_environment_reward_is_never_positive():
    env = EdgeCloudEnvironment(num_tasks=50)
    env.reset(seed=1)
    done = False
    while not done:
        _, reward, done, _, _ = env.step(env.action_space.sample())
        assert reward <= 0.0