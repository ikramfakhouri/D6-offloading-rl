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
