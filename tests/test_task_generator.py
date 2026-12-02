from pathlib import Path

import pytest

from env.task_generator import TaskGenerator

CONFIG = Path(__file__).parent.parent / "configs" / "tasks.yaml"


def test_same_seed_same_tasks():
    a = TaskGenerator(random_seed=42).generate_batch(20)
    b = TaskGenerator(random_seed=42).generate_batch(20)
    assert a == b


def test_different_seed_different_tasks():
    a = TaskGenerator(random_seed=1).generate_batch(20)
    b = TaskGenerator(random_seed=2).generate_batch(20)
    assert a != b


def test_batch_length():
    assert len(TaskGenerator().generate_batch(15)) == 15


def test_set_seed_resets_sequence():
    gen = TaskGenerator(random_seed=5)
    first = gen.generate_batch(10)
    gen.set_seed(5)
    assert gen.generate_batch(10) == first


@pytest.mark.parametrize("distribution", ["uniform", "lognormal"])
def test_values_within_ranges(distribution):
    gen = TaskGenerator(task_distribution=distribution, random_seed=0)
    for t in gen.generate_batch(200):
        assert 0.5 <= t.data_size <= 20.0
        assert 0.1 <= t.cpu_cycles <= 10.0
        assert 0.5 <= t.deadline <= 5.0
        assert t.priority in (1, 2, 3)


def test_creation_time_increasing():
    times = [t.creation_time for t in TaskGenerator(random_seed=0).generate_batch(50)]
    assert times == sorted(times)


def test_ids_are_sequential():
    ids = [t.task_id for t in TaskGenerator().generate_batch(5)]
    assert ids == [0, 1, 2, 3, 4]


def test_unknown_distribution_raises():
    with pytest.raises(ValueError):
        TaskGenerator(task_distribution="gaussian")


def test_from_yaml():
    gen = TaskGenerator.from_yaml(str(CONFIG))
    assert gen.task_distribution == "uniform"
    assert len(gen.generate_batch(3)) == 3