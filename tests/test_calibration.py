"""Tests de calibration (Tâche 6) : le problème doit être intéressant pour le RL.

Ils utilisent les VRAIS fichiers configs/nodes.yaml et configs/tasks.yaml.
Si quelqu'un modifie ces paramètres et qu'un test échoue, c'est que le problème
est devenu trop facile (une destination gagne partout) ou trop dur.
"""
import pytest

from scripts.calibrate import SCENARIOS, best_destination_shares, evaluate

STATIC_AND_RANDOM = ("tout_local", "tout_cloud", "aleatoire")


@pytest.fixture(scope="module")
def results():
    """{scénario: {politique: métriques}} calculé une seule fois."""
    policies = STATIC_AND_RANDOM + ("glouton", "anticipatif")
    return {name: {p: evaluate(p, rate) for p in policies}
            for name, rate in SCENARIOS.items()}


def test_each_destination_is_best_for_some_tasks():
    local, edge, cloud = best_destination_shares()
    assert local > 0.03 and edge > 0.03 and cloud > 0.03


def test_no_destination_is_best_for_all_tasks():
    assert max(best_destination_shares()) < 0.9


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_glouton_beats_static_and_random_policies(results, scenario):
    glouton = results[scenario]["glouton"]["reward"]
    for policy in STATIC_AND_RANDOM:
        assert glouton > results[scenario][policy]["reward"]


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_glouton_really_mixes_destinations(results, scenario):
    share = results[scenario]["glouton"]["share"]
    assert share[1] > 0.15 and share[2] > 0.15       # Edge ET Cloud utilisés


def test_best_destination_depends_on_load(results):
    low = results["charge_faible"]["glouton"]["share"]
    high = results["charge_elevee"]["glouton"]["share"]
    assert high[2] > low[2]                          # plus de Cloud sous forte charge


def test_more_load_means_more_missed_deadlines(results):
    missed = [results[s]["glouton"]["missed"] for s in SCENARIOS]
    assert missed == sorted(missed) and missed[-1] > missed[0]


@pytest.mark.parametrize("scenario", ["charge_moyenne", "charge_elevee"])
def test_room_to_beat_glouton(results, scenario):
    """Une politique qui anticipe la charge fait mieux que glouton : le RL a de la marge."""
    assert (results[scenario]["anticipatif"]["missed"]
            < results[scenario]["glouton"]["missed"] - 0.01)