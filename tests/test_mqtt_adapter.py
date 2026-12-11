"""Tests de l'adaptateur MQTT : conversions d'unités et horodatages."""
import io
import json
from contextlib import redirect_stdout

from scripts import mqtt_adapter as adapter


def _run_dry(policy="glouton", scenario="charge_moyenne", tasks=20, seed=100):
    buf = io.StringIO()
    with redirect_stdout(buf):
        adapter.run(policy, scenario, tasks, seed, adapter.Publisher("x", 0, True), 0)
    messages = []
    for line in buf.getvalue().splitlines():
        topic, _, payload = line.partition(" ")
        messages.append((topic, json.loads(payload)))
    return messages


def test_trois_messages_par_tache():
    messages = _run_dry(tasks=20)
    assert len(messages) == 60
    assert [t for t, _ in messages[:3]] == [
        "d6/tasks/new", "d6/decisions", "d6/results"]


def test_resultat_respecte_le_contrat():
    results = [m for t, m in _run_dry() if t == "d6/results"]
    for r in results:
        assert r["cible"] in ("local", "edge", "cloud")
        assert isinstance(r["deadline_respectee"], bool)
        assert r["reward"] <= 0
        assert r["latence"] > 0 and r["energie"] >= 0
        # la latence (ms) est la somme du calcul et du transfert
        assert abs(r["latence"] - (r["temps_calcul"] + r["temps_transfert"])) < 0.01


def test_echeance_en_millisecondes():
    tasks = [m for t, m in _run_dry() if t == "d6/tasks/new"]
    # configs/tasks.yaml : échéance entre 0,3 s et 2 s
    assert all(300 <= m["echeance"] <= 2000 for m in tasks)


def test_horodatages_strictement_croissants():
    stamps = [m["timestamp"] for _, m in _run_dry(tasks=50)]
    assert stamps == sorted(stamps)
    assert len(set(stamps)) == len(stamps)


def test_reproductible_pour_une_meme_graine():
    def contenu(messages):
        return [{k: v for k, v in m.items() if k != "timestamp"} for _, m in messages]
    assert contenu(_run_dry(seed=7)) == contenu(_run_dry(seed=7))


def test_task_message_includes_creation_time_and_keeps_other_fields():
    from env.task import Task

    task = Task.generate(
        task_id=42,
        data_size=8.5,
        cpu_cycles=1.8,
        deadline=0.9,
        priority=2,
        creation_time=12.3456789,
    )
    msg = adapter.build_task_message(task, "charge_moyenne", 100, "2026-12-08T10:00:00.000Z")
    assert msg == {
        "id": "t-000042",
        "timestamp": "2026-12-08T10:00:00.000Z",
        "taille": 8.5,
        "complexite": 1.8,
        "echeance": 900.0,
        "priorite": 2,
        "scenario": "charge_moyenne",
        "seed": 100,
        "creation_time": 12.345679,
    }

    tasks = [m for t, m in _run_dry(tasks=10) if t == "d6/tasks/new"]
    creation_times = [m["creation_time"] for m in tasks]
    assert all(isinstance(ct, float) and ct >= 0.0 for ct in creation_times)
    assert creation_times == sorted(creation_times)


def test_dqn_policy_runs_in_dry_run_and_compose_has_rl_profile(tmp_path):
    import yaml
    from pathlib import Path
    from agents.rl_agents import DQNAgent
    from env.environment import EdgeCloudEnvironment

    env = EdgeCloudEnvironment(num_tasks=10, random_seed=0)
    env.reset(seed=0)
    agent = DQNAgent(env=env, seed=0, learning_starts=10, batch_size=8, buffer_size=100)
    agent.train(timesteps=20)
    model_path = tmp_path / "dqn_tiny.zip"
    agent.save_model(model_path)

    buf = io.StringIO()
    with redirect_stdout(buf):
        adapter.run("DQN", "charge_moyenne", 5, 100, adapter.Publisher("x", 0, True), 0, model_path)
    lines = buf.getvalue().splitlines()
    assert len(lines) == 15
    decisions = [json.loads(l.partition(" ")[2]) for l in lines if l.startswith("d6/decisions")]
    assert len(decisions) == 5
    assert all(d["agent"] == "DQN" for d in decisions)

    compose = yaml.safe_load((Path(__file__).resolve().parent.parent / "infra" / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["decision-service"]["profiles"] == ["rl"]
