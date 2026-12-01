from env.task import Task, TaskStatus


def make_task():
    return Task(task_id=1, data_size=10.0, cpu_cycles=2.0,
                deadline=5.0, priority=1, creation_time=100.0)


def test_default_status_is_pending():
    assert make_task().status == TaskStatus.PENDING


def test_absolute_deadline():
    assert make_task().absolute_deadline == 105.0


def test_check_deadline_respected():
    assert make_task().check_deadline(now=103.0) is True


def test_check_deadline_missed():
    assert make_task().check_deadline(now=106.0) is False


def test_remaining_time():
    assert make_task().remaining_time(now=102.0) == 3.0


def test_requirements_keys():
    req = make_task().calculate_requirements()
    assert set(req) == {"data_size", "cpu_cycles", "deadline", "priority"}