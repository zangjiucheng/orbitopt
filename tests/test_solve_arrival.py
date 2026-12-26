"""The end of a route flown with an engine that needs time: an instant one gives the route's burn, the orbit is the
asked one, and the 3D scene goes on into it."""
import dataclasses
import json
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip("PySide6")

from test_mission_card import open_page, pump, qapp  # noqa: E402,F401
from test_solve_launch import JUPITER, MARS, VENUS_MARS, make, pytestmark  # noqa: E402,F401

from orbitopt.cli import main  # noqa: E402
from orbitopt.evolve.problems.gravity_assist import DAY_S, MU_PLANET, MU_SUN, planet_state  # noqa: E402
from orbitopt.scenes.scene_format import read_scene  # noqa: E402
from orbitopt.solve.arrival import ArrivalRequest, NoArrival, arrive, problems_of  # noqa: E402
from orbitopt.solve.arrival_commands import ARRIVAL, arrive_tour, read_arrival  # noqa: E402
from orbitopt.solve.commands import read  # noqa: E402
from orbitopt.solve.launch import G0_M_S2, LaunchRequest  # noqa: E402
from orbitopt.solve.launch_commands import launch_tour, read_launches  # noqa: E402
from orbitopt.solve.tour import RADIUS_KM, QuestionError, TourQuestion  # noqa: E402

INSTANT_N = 1e7


def question(route):
    return TourQuestion.from_dict(route[0])


@pytest.fixture(scope="module")
def mars():
    return arrive(question(MARS), MARS[1], ArrivalRequest(2000.0))


# --- the model ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("route, mass", [(MARS, 2000.0), (VENUS_MARS, 2000.0)], ids=["mars", "venus-mars"])
def test_an_instant_engine_makes_the_burn_of_the_route(route, mass):
    asked = question(route)
    found = arrive(asked, route[1], ArrivalRequest(mass, INSTANT_N))
    planned = asked.definition.evaluate(route[1]).insertion_dv_m_s
    # The route knows neither the planet's pull on the way in nor the correction, which are worth some m/s.
    assert found.burn_dv_m_s == pytest.approx(found.instant_dv_m_s, abs=0.05)
    assert found.burn_dv_m_s + found.correction_m_s == pytest.approx(planned, abs=3.0)
    assert found.lowest_km[0] == pytest.approx(asked.arrival_orbit_km[0], abs=0.1)
    assert not problems_of(asked, found)


def test_a_real_engine_reaches_the_asked_orbit_and_pays_for_its_time(mars):
    asked = question(MARS)
    assert not problems_of(asked, mars)
    assert (mars.low_km, mars.high_km) == pytest.approx(asked.arrival_orbit_km, abs=0.1)
    minutes = 1440.0 * (mars.burn.times[-1] - mars.burn.times[0])
    assert 25.0 < minutes < 40.0 and 20.0 < mars.burn_dv_m_s - mars.instant_dv_m_s < 100.0
    burned = 1000.0 * minutes * 60.0 / (320.0 * G0_M_S2)
    assert mars.burn.masses[0] - mars.burn.masses[-1] == pytest.approx(burned, rel=1e-6)


def test_the_final_orbit_flown_here_again(mars):
    """The correction leads from the route to the orbit when everything is integrated around the Sun by this test."""
    planet_mu, begin = MU_PLANET["mars"], mars.approach.times[0]
    state = np.concatenate((*(mine + its for mine, its in zip(
        (mars.approach.positions[0], mars.approach.velocities[0]), mars.home.at(begin))), mars.home.at(begin)[0],
        mars.home.at(begin)[1], [mars.approach.masses[0]]))

    def slope(_, s, thrust):
        away, against = s[:3] - s[6:9], s[3:6] - s[9:12]
        pull = -MU_SUN * s[:3] / np.linalg.norm(s[:3])**3 - planet_mu * away / np.linalg.norm(away)**3
        pull -= 0.001 * thrust / s[12] * against / np.linalg.norm(against)
        return np.concatenate((s[3:6], pull, s[9:12], -MU_SUN * s[6:9] / np.linalg.norm(s[6:9])**3,
                               [-thrust / (320.0 * G0_M_S2)]))

    after = 1.05 * mars.period_days * DAY_S
    for seconds, thrust in (((mars.burn.times[0] - begin) * DAY_S, 0.0),
                            ((mars.burn.times[-1] - mars.burn.times[0]) * DAY_S, 1000.0), (after, 0.0)):
        path = solve_ivp(slope, (0.0, seconds), state, args=(thrust,), method="DOP853", rtol=1e-12, atol=1e-6,
                         dense_output=True)
        state = path.y[:, -1]
    flown = path.sol(np.linspace(0.0, after, 20000))
    heights = np.linalg.norm(flown[:3] - flown[6:9], axis=0) - RADIUS_KM["mars"]
    assert heights.min() == pytest.approx(400.0, abs=5.0) and heights.max() == pytest.approx(44500.0, abs=50.0)


def test_another_planet():
    asked = question(JUPITER)
    found = arrive(asked, JUPITER[1], ArrivalRequest(1000.0))
    assert found.planet == "jupiter" and not problems_of(asked, found)
    assert -10.0 < found.late_days < -3.0  # Jupiter pulls it in earlier than a route without that pull says


def test_the_inclination(mars):
    asked = question(MARS)
    polar = arrive(asked, MARS[1], ArrivalRequest(2000.0, inclination_deg=90.0))
    assert polar.inclination_deg == pytest.approx(90.0, abs=0.1) and not problems_of(asked, polar)
    assert mars.inclination_deg == pytest.approx(mars.inclination_limits_deg[0], abs=0.1)
    with pytest.raises(NoArrival, match="inclination from 30.8 to 149.2 degrees, not 5"):
        arrive(asked, MARS[1], ArrivalRequest(2000.0, inclination_deg=5.0))


def test_what_does_not_work_says_why(mars):
    asked = question(MARS)
    with pytest.raises(NoArrival, match="20 N is too weak"):
        arrive(asked, MARS[1], ArrivalRequest(2000.0, 20.0))
    wrong = dataclasses.replace(mars, high_km=50000.0, lowest_km=(447.0, 90.0), reflight_km=(0.0, 900.0))
    high, low, second = problems_of(asked, wrong)
    assert "50,000 km instead of" in high and "comes down to 90 km" in low and "another orbit" in second
    with pytest.raises(QuestionError) as error:
        ArrivalRequest(0.0, thrust_n=math.nan)
    assert set(error.value.problems) == {"mass_kg", "thrust_n"}
    with pytest.raises(QuestionError, match="mass_kg"):
        ArrivalRequest.from_dict({})


# --- the record, the scene and the card ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def flown(tmp_path_factory):
    folder = make(tmp_path_factory.mktemp("arrival").resolve() / "mars", MARS)
    launch_tour(folder, LaunchRequest("cape-canaveral", "falcon-heavy", 2500))
    return folder, arrive_tour(folder, {})


def test_the_scene_goes_from_the_pad_into_the_orbit(flown):
    folder, record = flown
    scene, launch = read_scene(record["scene"]), read_launches(folder)["launches"][0]
    assert record["works"] and record["request"]["mass_kg"] == pytest.approx(2500.0, abs=0.01)
    bodies = {body["id"]: body for body in scene["bodies"]}
    before = {body["id"]: body for body in read_scene(launch["scene"])["bodies"]}
    trail = {key: np.array(value) for key, value in bodies["spacecraft"]["trail"].items()}
    assert trail["positions"][0].tolist() == before["spacecraft"]["trail"]["positions"][0]
    # Nowhere does it jump: each step is what its two speeds cover, but for the bend of the path between them.
    steps = np.diff(trail["times"])
    covered = 0.5 * (trail["velocities"][1:] + trail["velocities"][:-1]) * steps[:, None]
    late = trail["times"][1:] > trail["times"][-1] - 25.0
    assert (steps >= 0.0).all()  # the end of one part is the start of the next
    assert np.linalg.norm(np.diff(trail["positions"], axis=0) - covered, axis=1)[late].max() < 3000.0

    target = bodies["mars"]
    start = scene["timeline"]["referenceEpochEt"] / DAY_S
    times = np.array(target["trail"]["times"])
    end = np.array([np.interp(trail["times"][-1], times, axis) for axis in np.array(target["trail"]["positions"]).T])
    height = np.linalg.norm(trail["positions"][-1] - end) - RADIUS_KM["mars"]
    assert 350.0 < height < 44600.0 and target["radius"] == RADIUS_KM["mars"]
    assert np.linalg.norm(end - planet_state("mars", start + times[-1])[0]) < 5000.0  # and Mars is where it belongs
    assert [event["label"] for event in scene["timeline"]["events"]][-4:] == [
        "Correction of the approach", "Braking burn", "Lowest point over Mars", "In the final orbit"]
    assert scene["verification"]["result"] == "passed"


def test_an_answer_without_a_route_has_no_arrival():
    found = {"answer": {"found": False, "route": None}, "question": MARS[0], "directory": "nowhere"}
    assert read_arrival(found, []) == {"state": "none", "record": None, "spacecraft": {}}


def test_the_mission_step(flown, open_page, qapp, capsys):  # noqa: F811
    folder = flown[0]
    page = open_page(folder.parent)
    card, panel, opened = page.answer, page.answer.arrival, []
    page.scene_requested.connect(lambda path, label: opened.append(path))
    assert card.step_states["Arrival"].text() == "in orbit, 400 × 44,500 km"
    assert card.step_states["3D view"].text() == "liftoff to orbit"
    card.step_buttons["Arrival"].click()
    assert panel.isVisibleTo(card) and panel.mass.value() == pytest.approx(2500.0, abs=0.1)
    panel.scene_button.click()
    card.step_buttons["3D view"].click()
    assert opened == [str(folder / "arrival.scene.json")] * 2

    panel.thrust.setValue(1.0)
    panel.button.click()
    pump(qapp, lambda: card.step_states["Arrival"].text() == "does not work", 120.0)
    assert "too weak" in panel.verdict.text() and not panel.scene_button.isVisibleTo(card)
    assert panel.thrust.value() == 1.0 and not (folder / "arrival.scene.json").exists()

    launch_tour(folder, LaunchRequest("cape-canaveral", "falcon-heavy", 2400))
    found, launches = read(folder), read_launches(folder)["launches"]
    launches = [{**launch, "ascent": {"record": None}} for launch in launches]
    assert read_arrival(found, launches)["state"] == "outdated"

    with pytest.raises(SystemExit) as ended:
        main(["solve", "arrival", str(folder)])
    text, kept = capsys.readouterr().out, json.loads((folder / ARRIVAL).read_text())
    assert ended.value.code == 0 and "reaches its orbit at Mars" in text and "not modelled" in text
    assert kept["request"]["mass_kg"] == pytest.approx(2400.0, abs=0.01)
    with pytest.raises(SystemExit) as ended:
        main(["solve", "arrival", str(folder), "--thrust", "0"])
    assert ended.value.code == 2 and "thrust_n" in capsys.readouterr().err
