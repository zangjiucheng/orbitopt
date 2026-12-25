"""A route flown many times with errors: without errors it is the route, and the interval holds the rate."""
import json
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip("PySide6")

from test_mission_card import open_page, pump, qapp  # noqa: E402,F401
from test_solve_launch import JUPITER, MARS, VENUS_MARS, make, pytestmark  # noqa: E402,F401

from orbitopt.cli import main  # noqa: E402
from orbitopt.evolve.problems.gravity_assist import AU_KM, DAY_S, MU_PLANET, MU_SUN  # noqa: E402
from orbitopt.solve import reliability  # noqa: E402
from orbitopt.solve.launch import LaunchRequest  # noqa: E402
from orbitopt.solve.launch_commands import launch_tour  # noqa: E402
from orbitopt.solve.reliability import (  # noqa: E402
    NO_ERRORS, Errors, ReliabilityRequest, assess, fly, fly_many, limits_text, needed, share)
from orbitopt.solve.reliability_commands import RELIABILITY, assess_tour  # noqa: E402
from orbitopt.solve.tour import RADIUS_KM, QuestionError, TourQuestion  # noqa: E402

ROUTES = pytest.mark.parametrize("route", [VENUS_MARS, MARS, JUPITER], ids=["venus-mars", "mars", "jupiter"])


def definition(route):
    return TourQuestion.from_dict(route[0]).definition


def integrate(position, velocity, seconds, mu):
    def slope(_, s):
        return np.concatenate((s[3:], -mu * s[:3] / np.linalg.norm(s[:3])**3))

    end = solve_ivp(slope, (0.0, seconds), np.concatenate((position, velocity)), method="DOP853", rtol=1e-12,
                    atol=1e-9, dense_output=True)
    return end


# --- one flight -------------------------------------------------------------------------------------------------

@ROUTES
def test_without_errors_it_is_the_route(route):
    problem, x = definition(route), route[1]
    planned = problem.evaluate(x)
    flight = fly(problem, x, planned, NO_ERRORS, np.random.default_rng(3))
    assert not flight.lost and flight.total_m_s < 0.01  # the search leaves flyby burns of some mm/s, which are not made
    heights = [radius - RADIUS_KM[planet] for planet, radius in zip(problem.sequence[1:], planned.flyby_radius_km)]
    heights.append(problem.arrival_pericentre_km - RADIUS_KM[problem.sequence[-1]])
    assert flight.altitudes_km == pytest.approx(heights, abs=0.01)


@pytest.mark.parametrize("speed", [25.0, 42.0, 50.0], ids=["ellipse", "near parabola", "hyperbola"])
def test_the_coast_is_the_integrated_one(speed):
    position, velocity = np.array([AU_KM, 0.0, 1e6]), np.array([3.0, speed, 1.0])
    there, moving = reliability._coast(position, velocity, 200 * DAY_S)
    end = integrate(position, velocity, 200 * DAY_S, MU_SUN).y[:, -1]
    assert np.linalg.norm(there - end[:3]) < 1.0 and np.linalg.norm(moving - end[3:]) < 1e-6


@pytest.mark.parametrize("miss", [(0.0, 0.0, 0.0), (40.0, -25.0, 60.0)], ids=["on target", "beside it"])
def test_a_flyby_turns_as_the_integrated_one(miss):
    """From far away on the straight approach, past Earth and far away again, without the formulas for the turn."""
    mu, incoming, leaving = MU_PLANET["earth"], np.array([6.0, 5.0, 1.0]), np.array([7.6, 1.5, 1.5])
    leaving = leaving * np.linalg.norm(incoming) / np.linalg.norm(leaving)
    wanted, away = reliability._aim(incoming, leaving, 0.0, 6500.0, 9000.0, mu)
    point = reliability._offset(incoming, wanted, mu) * away + np.array(miss)
    radius, side = reliability._pericentre(incoming, point, mu)
    after = reliability._turned(incoming, 0.0, radius, side, mu, NO_ERRORS, np.zeros(3))
    if not any(miss):
        assert after == pytest.approx(leaving, abs=1e-9)
    speed = np.linalg.norm(incoming)
    along = incoming / speed
    point = point - (point @ along) * along
    far = 4e8
    # The state on the hyperbola at this distance: energy and angular momentum of the straight approach.
    fast = math.sqrt(speed**2 + 2 * mu / far)
    sideways = np.linalg.norm(point) * speed / far
    # Its asymptote is turned from the radius by the angle still to go, found from the orbit equation.
    momentum = np.linalg.norm(point) * speed
    eccentricity = math.sqrt(1 + (speed * momentum / mu)**2)
    last, now = math.acos(-1 / eccentricity), math.acos((momentum**2 / mu / far - 1) / eccentricity)
    unit = point / np.linalg.norm(point)
    angle = last - now
    outward = -math.cos(angle) * along + math.sin(angle) * unit
    square = math.sin(angle) * along + math.cos(angle) * unit
    velocity = -math.sqrt(fast**2 - sideways**2) * outward + sideways * square
    flown = integrate(far * outward, velocity, 2.2 * far / speed, mu)
    lowest = min(np.linalg.norm(flown.sol(t)[:3]) for t in np.linspace(0.9 * far / speed, 1.1 * far / speed, 200_001))
    assert lowest == pytest.approx(radius, abs=0.5)
    end = flown.y[3:, -1]
    assert np.linalg.norm(end / np.linalg.norm(end) - after / np.linalg.norm(after)) < 2e-4


def test_larger_errors_cost_more_and_a_lost_spacecraft_fails():
    problem, x = definition(JUPITER), JUPITER[1]
    small, large = (np.median([flight.total_m_s for flight in fly_many(problem, x, errors, 60, 1)])
                    for errors in (Errors(), Errors(*[3 * value for value in vars(Errors()).values()])))
    assert 2.0 * small < large < 4.0 * small
    blind = fly_many(problem, x, Errors(position_km=300.0), 60, 1)
    lost = [flight for flight in blind if flight.lost]
    assert lost and all(math.isinf(flight.total_m_s) and ("hit" in flight.lost or "atmosphere" in flight.lost)
                        for flight in lost)


# --- the numbers ------------------------------------------------------------------------------------------------

def test_other_samples_give_a_rate_inside_the_interval():
    problem, x = definition(JUPITER), JUPITER[1]
    first = assess(problem, x, ReliabilityRequest(reserve_m_s=90, samples=400, seed=1))
    assert first == assess(problem, x, ReliabilityRequest(reserve_m_s=90, samples=400, seed=1))
    others = [flight.total_m_s for flight in fly_many(problem, x, Errors(), 1500, 2)]
    success = first["success"]
    assert 0.5 < success["rate"] < 0.95
    assert success["low"] < np.mean([cost <= 90 for cost in others]) < success["high"]
    for row in first["needed_m_s"][:2]:
        assert row["low_m_s"] < np.quantile(others, row["part"]) < row["high_m_s"]
    alone = {row["error"]: row["m_s"] for row in first["alone"]}
    assert max(alone.values()) < first["needed_m_s"][2]["m_s"] < sum(alone.values())


def test_the_interval_is_the_exact_one():
    assert share(1000, 1000)["low"] == pytest.approx(0.025**(1 / 1000)) and share(1000, 1000)["high"] == 1.0
    assert share(0, 1000)["low"] == 0.0
    row = needed([1.0] * 50 + [math.inf] * 50, 0.99)
    assert row["m_s"] is None and needed([1.0] * 50 + [math.inf] * 50, 0.3)["m_s"] == 1.0


@pytest.mark.parametrize("bad", [{"reserve_m_s": -1}, {"samples": 5}, {"samples": 200.0}, {"seed": -1}, {"what": 1}])
def test_a_bad_request_names_the_field(bad):
    with pytest.raises(QuestionError) as caught:
        ReliabilityRequest.from_dict(bad)
    assert set(caught.value.problems) == set(bad)


# --- kept, printed and shown ------------------------------------------------------------------------------------

def test_the_mission_step(tmp_path, open_page, qapp, capsys):  # noqa: F811
    folder = make((tmp_path / "runs").resolve() / "evm", VENUS_MARS)
    page = open_page(folder.parent)
    card, panel = page.answer, page.answer.reliability
    assert card.step_states["Reliability"].text() == "not assessed yet"
    card.step_buttons["Reliability"].click()
    assert panel.isVisibleTo(card) and not card.body.isVisibleTo(card) and not panel.result.isVisibleTo(card)
    panel.samples.setValue(100)
    panel.button.click()
    assert not panel.button.isEnabled()
    pump(qapp, lambda: panel.result.isVisibleTo(card), 60)
    kept = json.loads((folder / RELIABILITY).read_text())
    assert kept == json.loads(json.dumps(assess_tour(folder, ReliabilityRequest(samples=100))))
    assert kept["mission"]["from"] == "route" and kept["propellant"] is None and limits_text(kept) == ""
    assert "of 100 flights stay on course with 100 m/s" in panel.verdict.text() and panel.steps.rowCount() == 3
    assert card.step_states["Reliability"].text().endswith("on course")

    launched = launch_tour(folder, LaunchRequest("wenchang", "long-march-5", 3000))
    page._submit()
    pump(qapp, lambda: card.step_states["Reliability"].text() == "mission changed since")
    assert not panel.result.isVisibleTo(card) and "not shown" in panel.note.text()
    with pytest.raises(SystemExit) as ended:
        main(["solve", "reliability", str(folder), "--samples", "100"])
        raise SystemExit(0)
    assert ended.value.code == 0
    text, kept = capsys.readouterr().out, json.loads((folder / RELIABILITY).read_text())
    assert kept["mission"]["launch"] == launched["name"] and kept["mission"]["x"] == launched["route"]["x"]
    assert "on top of the reserve" in text and "when the whole reserve is spent" in text
    mass = kept["propellant"]
    assert mass["mass_at_target_kg"] == launched["masses"][-1]["mass_after_kg"]
    assert mass["with_reserve_spent_kg"] / mass["mass_at_target_kg"] == pytest.approx(math.exp(-100 / 320 / 9.80665))
    with pytest.raises(SystemExit) as ended:
        main(["solve", "reliability", str(folder), "--samples", "3"])
    assert ended.value.code == 2 and "samples" in capsys.readouterr().err
