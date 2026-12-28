"""``solve``: answer one trajectory question, check the answer and keep it."""
from __future__ import annotations

import json


def _cmd_solve(args):
    """`orbitopt solve tour`. Exit 0: a route was found and passed the re-flight. 1: not. 2: the request is wrong."""
    import sys

    from orbitopt.solve.commands import solve_tour
    from orbitopt.solve.search import SolveError

    def progress(done, total):
        if sys.stderr.isatty():
            print(f"\rsearching: {done} of {total} seeds done", end="\n" if done == total else "", file=sys.stderr,
                  flush=True)

    try:
        question, solver, directory = _request(args)
        found = solve_tour(question, directory, solver=solver, workers=args.workers, progress=progress)
    except KeyboardInterrupt:
        print("\ninterrupted; the same command goes on from here", file=sys.stderr)
        raise SystemExit(130) from None
    except (ValueError, OSError, SolveError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(found, indent=2, ensure_ascii=False) if args.json else _text(found))
    raise SystemExit(0 if found["check"] and found["check"]["reflight"]["result"] == "passed" else 1)


def _cmd_launch(args):
    """`orbitopt solve launch`. Exit 0: the launch works, or the table is printed. 1: it does not work. 2: the request
    is wrong."""
    import sys

    from orbitopt.solve.launch import LaunchRequest
    from orbitopt.solve.launch_commands import compare_tour, launch_tour

    given = {name: value for name, value in (("site", args.site), ("vehicle", args.vehicle),
                                             ("payload_kg", args.payload_kg), ("isp_s", args.isp)) if value is not None}
    try:
        if args.site is None and args.vehicle is None:
            found, works = compare_tour(args.directory), True
            text = _options_text(found, args.payload_kg)
        else:
            found = launch_tour(args.directory, LaunchRequest.from_dict(given))
            text, works = _launch_text(found), found["works"]
    except (ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(found, indent=2, ensure_ascii=False) if args.json else text)
    raise SystemExit(0 if works else 1)


def _cmd_ascent(args):
    """`orbitopt solve ascent`. Exit 0: flown, and the mission works with it. 1: the ascent failed, or the mission does
    not work with it. 2: nothing could be flown."""
    from orbitopt.solve.ascent_commands import fly_launch

    _fly(args, lambda **search: fly_launch(args.directory, args.launch, **search), _ascent_text)


def _cmd_orbit(args):
    """`orbitopt solve orbit`. Exit 0: flown, and every check passed. 1: it does not work. 2: nothing could be
    flown."""
    from orbitopt.solve.orbit import default_folder, launch_to_orbit, searches

    asked = args.site, args.vehicle, args.orbit, args.date
    folder = args.output or default_folder(*asked, args.payload_kg)
    _fly(args, lambda **search: launch_to_orbit(*asked, folder, payload_kg=args.payload_kg, **search), _orbit_text,
         searches(args.payload_kg))


def _cmd_reliability(args):
    """`orbitopt solve reliability`. Exit 0: assessed, whatever the rate is. 2: the request is wrong."""
    import sys

    from orbitopt.solve.reliability import ReliabilityRequest
    from orbitopt.solve.reliability_commands import assess_tour

    given = {name: value for name, value in (("reserve_m_s", args.reserve), ("samples", args.samples),
                                             ("seed", args.seed)) if value is not None}

    def progress(done, total):
        if sys.stderr.isatty():
            print(f"\rflying: {done:,} of {total:,}", end="\n" if done == total else "", file=sys.stderr, flush=True)

    try:
        found = assess_tour(args.directory, ReliabilityRequest.from_dict(given), progress=progress)
    except KeyboardInterrupt:
        print("\ninterrupted; nothing is kept", file=sys.stderr)
        raise SystemExit(130) from None
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(found, indent=2, ensure_ascii=False) if args.json else _reliability_text(found))


def _cmd_arrival(args):
    """`orbitopt solve arrival`. Exit 0: the spacecraft reaches the orbit. 1: it does not. 2: the request is wrong."""
    import sys

    from orbitopt.solve.arrival_commands import arrive_tour

    given = {name: value for name, value in (("mass_kg", args.mass_kg), ("thrust_n", args.thrust), ("isp_s", args.isp),
                                             ("inclination_deg", args.inclination)) if value is not None}
    if args.engine is not None:
        from orbitopt.launch.spacecraft_engines import get_spacecraft_engine
        try:
            engine = get_spacecraft_engine(args.engine)
            specs = engine.to_arrival_kwargs(count=args.engine_count)
        except (KeyError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            raise SystemExit(2) from None
        given.setdefault("thrust_n", specs["thrust_n"])
        given.setdefault("isp_s", specs["isp_s"])
    try:
        found = arrive_tour(args.directory, given)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(found, indent=2, ensure_ascii=False) if args.json else _arrival_text(found))
    raise SystemExit(0 if found["works"] else 1)


def _fly(args, fly, text, searches=1):
    """Run ``fly(generations=, workers=, progress=)``, a search of simulated ascents, and print what it found."""
    import os
    import signal
    import sys
    import warnings

    from orbitopt.solve.ascent import GENERATIONS, default_workers, expected_seconds

    workers = args.workers or default_workers()
    generations = args.generations or GENERATIONS
    shown = [""]

    def progress(step, done, total):
        line = f"{step}: {done:,} of {total:,} simulated ascents" if step == "searching" else step
        if sys.stderr.isatty():
            print(f"\r{line:<60}", end="", file=sys.stderr, flush=True)
        elif step != shown[0]:
            print(line, file=sys.stderr, flush=True)
        shown[0] = step

    def end(number, frame):
        raise KeyboardInterrupt

    # Whoever ends this process ends the simulations too: the search cleans up after an interrupt only.
    signal.signal(signal.SIGTERM, end)
    # Every simulation would say that the Earth's rotation is not known years ahead. The processes that fly them only
    # listen to the environment.
    expected = ("ERFA function", "Tried to get polar motions")
    os.environ["PYTHONWARNINGS"] = ",".join(filter(None, (os.environ.get("PYTHONWARNINGS"),
                                                          *(f"ignore:{message}" for message in expected))))
    for message in expected:
        warnings.filterwarnings("ignore", message=message)
    minutes = searches * expected_seconds(workers, generations) / 60
    print(f"flying with {workers} processes, about {minutes:.0f} minutes", file=sys.stderr, flush=True)
    try:
        found = fly(generations=generations, workers=workers, progress=progress)
    except KeyboardInterrupt:
        print("\ninterrupted; nothing is kept of the ascent", file=sys.stderr)
        raise SystemExit(130) from None
    except (ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    if sys.stderr.isatty():
        print(file=sys.stderr)
    print(json.dumps(found, indent=2, ensure_ascii=False) if args.json else text(found))
    raise SystemExit(0 if found["works"] else 1)


def _request(args):
    """The question, the solver's source and the directory. Flags win over the same field of a JSON question."""
    import sys
    from pathlib import Path

    from orbitopt.solve.commands import QUESTION, SOLVER, default_name
    from orbitopt.solve.search import BUILT_IN_SOLVER
    from orbitopt.solve.tour import TourQuestion

    data, solver, directory = {}, BUILT_IN_SOLVER, args.output
    given = args.question
    if given is not None:
        inline = given.lstrip().startswith("{")  # looked at first, because a long text is not even a legal path
        if not inline and (Path(given) / QUESTION).is_file():
            solver, directory = (Path(given) / SOLVER).read_text(encoding="utf-8"), directory or given
            data = json.loads((Path(given) / QUESTION).read_text(encoding="utf-8"))["question"]
        else:
            data = json.loads(given if inline else sys.stdin.read() if given == "-"
                              else Path(given).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("a question is a JSON object")
    flags = {
        "planets": args.planets and [name for name in args.planets.replace("-", ",").split(",") if name],
        "launch_from": args.launch_from, "launch_to": args.launch_to, "max_total_days": args.max_days,
        "leg_days": args.leg_days and [None if leg == "auto" else _range(leg) for leg in args.leg_days],
        "flyby_altitude_km": args.flyby_altitude and [None if value == "auto" else float(value)
                                                      for value in args.flyby_altitude],
        "arrival_orbit_km": args.arrival_orbit, "effort": args.effort}
    question = TourQuestion.from_dict({**data, **{name: value for name, value in flags.items() if value is not None}})
    if args.solver is not None:
        solver = Path(args.solver).read_text(encoding="utf-8")
    return question, solver, directory or Path("runs") / default_name(question, solver)


def _range(text):
    try:
        low, high = map(float, text.split(":"))
    except ValueError:
        raise ValueError(f"--leg-days: {text!r} is not SHORTEST:LONGEST in days or auto") from None
    return [low, high]


def _text(found):
    answer, check = found["answer"], found["check"]
    lines = [found["title"]]
    if not answer["found"]:
        return "\n".join([*lines, f"  {answer['agreement']['text']}",
                          "  Allow a longer launch window, more flight time or lower flybys, or try more effort.",
                          f"  kept in      {found['directory']}"])
    route = answer["route"]
    days = route["flight_days"]
    lines += [f"  total delta-v  {route['total_dv_m_s']:,.1f} m/s",
              f"  flight time    {days:,.0f} days ({days / 365.25:.1f} years)", ""]
    for event in route["events"]:
        planet, detail = event["planet"].capitalize(), ""
        if event["kind"] == "flyby":
            detail = ("no turn" if event["altitude_km"] is None else
                      f"altitude {event['altitude_km']:,.0f} km, at least {event['lowest_allowed_km']:,.0f}")
        elif event["kind"] == "arrival":
            detail = "into an orbit of {:,.0f} by {:,.0f} km altitude".format(*event["orbit_km"])
        lines.append(f"  {event['date'][:10]}  {event['kind']:<8}{planet:<8}{event['burn_m_s']:>10,.1f} m/s  "
                     f"{detail}".rstrip())
    flight, planets = check["reflight"], check["planets"]
    lines += ["", f"  searches   {answer['agreement']['text']}",
              f"  re-flight  {flight['result'].upper()}: every leg and burn computed again by other means"]
    lines += [f"               {row['name'].lower()}: off by at most {row['worst']:.2g} {row['unit']}, limit "
              f"{row['limit']:g} {row['unit']}" for row in flight["measures"]]
    lines += [f"               {failure}" for failure in flight["failures"]]
    if planets["result"] == "not_checked":
        lines.append(f"  planets    NOT CHECKED: {planets['reason']}")
    else:
        lines.append(f"  planets    {planets['result'].upper()}: positions compared with {planets['source']}")
        lines += [f"               {entry['date'][:10]} {entry['planet'].capitalize():<8}"
                  f"{entry['difference_km']:>12,.0f} km apart, limit {entry['limit_km']:,.0f} km"
                  for entry in planets["encounters"]]
    lines += ["  not modelled"] + [f"    - {text}" for text in answer["not_modelled"]]
    lines += ["", "  Dates are TDB, about a minute ahead of UTC. The lowest cost found is not a proven minimum.",
              f"  kept in    {found['directory']}", f"  3D view    orbitopt view {found['scene']}"]
    return "\n".join(lines)


def _launch_text(found):
    request, launch, before = found["request"], found["launch"], found["before"]
    lines = [f"{found['vehicle_name']} from {found['site_name']} with {request['payload_kg']:,.0f} kg",
             "  " + ("WORKS: the launch and the route agree" if found["works"] else "DOES NOT WORK")]
    lines += [f"    - {problem}" for problem in found["problems"]]
    if launch is None:
        return "\n".join(lines)
    route, rocket, edge = found["route"], found["rocket"], found["edge"]
    most = rocket["max_payload_kg"]
    low, high = rocket["c3_range_km2_s2"]
    lines += [
        "", f"  liftoff        {launch['liftoff_utc'].replace('T', ' ')} UTC, heading {launch['azimuth_deg']:.1f} deg",
        f"  parking orbit  {launch['parking_altitude_km']:.0f} km, {launch['coast_s'] / 60:.0f} min until the escape "
        f"burn (the stage can wait {rocket['max_coast_s'] / 60:.0f})",
        f"  escape burn    {launch['escape_burn_utc'].replace('T', ' ')} UTC, "
        f"{launch['escape_burn_m_s']:,.1f} m/s from the parking orbit, by the rocket",
        f"  speed left     {launch['excess_speed_m_s']:,.1f} m/s after escaping, C3 {launch['c3_km2_s2']:.2f} km2/s2",
        f"  agreement      the route departs {abs(launch['mismatch_s']):.2f} s from the escape burn, limit "
        f"{launch['tolerance_s']:g} s, after {launch['rounds']} rounds", "",
        f"  route          {'before':>20}  {'with this launch':>20}",
        f"    departure    {before['departure']:>20}  {launch['route_departure_tdb']:>20}  TDB",
        f"    total        {before['total_dv_m_s']:>16,.1f} m/s  {route['total_dv_m_s']:>16,.1f} m/s",
        "    The total counts the speed left after escaping, not the escape burn.", "",
        f"  payload        at most {most:,.0f} kg to this C3 with this launch, public estimate" if most is not None else
        f"  payload        no figure in the public table, which covers C3 {low:g} to {high:g}",
        f"  mass           {request['payload_kg']:,.0f} kg after separation, engine with Isp {request['isp_s']:g} s "
        "(your choice; 320 s is an assumption)"]
    lines += [f"    {row['planet'].capitalize():<12}{row['burn_m_s']:>9,.1f} m/s  leaves "
              f"{row['mass_after_kg']:>9,.0f} kg" for row in found["masses"]]
    lines += [f"  checks         re-flight {found['check']['reflight']['result']}, planets "
              f"{found['check']['planets']['result']}, escape {sum(launch['checks'].values())} of "
              f"{len(launch['checks'])}",
              f"  near Earth     {edge['days_after_burn']:.1f} days after the burn the spacecraft is "
              f"{edge['from_route_km']:,.0f} km from the route,",
              f"                 and {edge['correction_m_s']:.0f} m/s there would put it on course. No total has this.",
              "  not modelled"] + [f"    - {text}" for text in found["not_modelled"]]
    lines += ["  sources"] + [f"    - {item['item']}: {item['provenance'].replace('_', ' ')}, {item['source']}"
                              for item in rocket["sources"]]
    if found["scene"]:
        lines += ["", f"  3D view        orbitopt view {found['scene']}"]
    return "\n".join(lines)


def _ascent_text(found):
    from orbitopt.solve.ascent_commands import change_text

    verdict = ("NOT FLOWN: the launch keeps its simple arc" if not found["flown"] else
               "WORKS: the ascent was flown and checked, and the route follows from its orbit" if found["works"] else
               "FLOWN, BUT THE MISSION DOES NOT WORK WITH IT")
    lines = [f"Ascent of {found['vehicle_name']} from {found['site_name']}, "
             f"flown by the model {found['model']['name']}",
             f"  {verdict}", *(f"    - {problem}" for problem in found["problems"])]
    if found["flown"]:
        launch, books, edge = found["launch"], found["books"], found["edge"]
        table = books["table_payload_kg"]
        lines += ["", f"  {'':<20}{'simple arc':>22}{'flown':>22}"]
        lines += [f"  {row['what']:<20}{change_text(row, 'planned'):>22}{change_text(row, 'flown'):>22}"
                  for row in found["changes"]]
        lines += [
            f"  agreement    the route departs {abs(launch['mismatch_s']):.2f} s from the escape burn, limit "
            f"{launch['tolerance_s']:g} s", "", "  checks of the ascent"]
        lines += [f"    {'passed' if gate['passed'] else 'FAILED'}  {gate['name']}: {gate['found']}, allowed "
                  f"{gate['allowed']}" for gate in found["gates"]]
        lines += [
            "", f"  in the parking orbit {books['mass_in_orbit_kg']:,.0f} kg: stage {books['empty_stage_kg']:,.0f}, "
            f"payload {books['payload_kg']:,.0f}, propellant {books['propellant_left_kg']:,.0f}",
            f"  the escape burn takes {books['escape_propellant_kg']:,.0f} kg of propellant",
            f"  most payload to this C3: about {max(0.0, books['most_payload_kg']):,.0f} kg by this model, "
            + (f"{table:,.0f} kg by the public table" if table is not None else "no figure in the public table"),
            f"  near Earth   {edge['days_after_burn']:.1f} days after the burn the spacecraft is "
            f"{edge['from_route_km']:,.0f} km from the route"]
        lines += ["  not modelled"] + [f"    - {text}" for text in found["not_modelled"]]
    if found["run"]:
        lines += ["", f"  flight       {found['run']}"]
    if found["scene"]:
        lines += [f"  3D view      orbitopt view {found['scene']}"]
    return "\n".join(lines)


def _orbit_text(found):
    payload, model = found["payload_kg"], found["model"]
    lines = [f"{found['vehicle']} from {found['site']} into {found['orbit']}",
             "  " + ("WORKS: the ascent was flown and checked" if found["works"] else "DOES NOT WORK"),
             *(f"    - {problem}" for problem in found["problems"])]
    if found["liftoff_utc"]:
        lines += ["", f"  liftoff      {found['liftoff_utc']}"]
    if found["gates"]:
        lines += [f"  payload      {payload:,.0f} kg", "", "  checks of the ascent"]
        lines += [f"    {'passed' if gate['passed'] else 'FAILED'}  {gate['name']}: {gate['found']}, allowed "
                  f"{gate['allowed']}" for gate in found["gates"]]
    if model:
        lines += ["", f"  flown by the model {model['name']}", *(f"    - {text}" for text in model["notes"])]
    lines += ["", f"  report       {found['report']}"]
    if found["run"]:
        lines += [f"  flight       {found['run']}"]
    if found["scene"]:
        lines += [f"  3D view      orbitopt view {found['scene']}"]
    return "\n".join(lines)


def _reliability_text(found):
    from orbitopt.solve.reliability import ERROR_NAMES, FLOWN, limits_text, reserve_text, success_text

    result = found["result"]
    lines = [success_text(found), f"  flown          {FLOWN[found['mission']['from']]}", "",
             "  reserve that is enough for"]
    lines += [f"    {row['part']:>4.0%} of flights  {reserve_text(row)}" for row in result["needed_m_s"]]
    lines += ["", f"  {'corrections, m/s':<26}{'half need less':>16}{'99% need less':>16}"]
    lines += [f"    {row['what']:<24}{row['median_m_s']:>16,.1f}{row['p99_m_s']:>16,.1f}" for row in result["steps"]]
    lines += ["", "  one kind of error alone, reserve for 99% of flights"]
    lines += [f"    {ERROR_NAMES[row['error']]:<24}{reserve_text(row)}" for row in result["alone"]]
    lines += ["", f"  {'lowest altitude, km':<26}{'planned':>12}{'99% of flights':>24}{'atmosphere':>12}"]
    lines += [f"    {row['planet'].capitalize():<24}{row['planned_km']:>12,.0f}"
              f"{row['low_km']:>14,.0f} to{row['high_km']:>7,.0f}{row['atmosphere_km']:>12,.0f}"
              for row in result["passes"]]
    if text := limits_text(found):
        lines += [f"    {text}"]
    if mass := found["propellant"]:
        lines += ["", f"  mass at the target {mass['mass_at_target_kg']:,.0f} kg, or "
                  f"{mass['with_reserve_spent_kg']:,.0f} kg when the whole reserve is spent"]
    lines += ["  errors, one sigma"] + [f"    - {text}" for text in found["sources"]]
    return "\n".join([*lines, "  not modelled", *(f"    - {text}" for text in found["not_modelled"])])


def _arrival_text(found):
    from orbitopt.solve.arrival_commands import facts, verdict_text

    request = found["request"]
    lines = [verdict_text(found), f"  spacecraft     {request['mass_kg']:,.0f} kg, engine of "
                                  f"{request['thrust_n']:,.0f} N with Isp {request['isp_s']:g} s", ""]
    lines += [f"  {name:<32}{value}" for name, value in facts(found)]
    if found["checks"]:
        lines += ["", "  checks"]
    lines += [f"    {'passed' if check['passed'] else 'FAILED'}  {check['name']}: {check['found']}, allowed "
              f"{check['allowed']}" for check in found["checks"]]
    lines += ["  not modelled"] + [f"    - {text}" for text in found["not_modelled"]]
    if found["scene"]:
        lines += ["", f"  3D view        orbitopt view {found['scene']}"]
    return "\n".join(lines)


def _options_text(found, payload_kg):
    """One line for each site and liftoff, because a rocket that cannot wait long takes another window."""
    from orbitopt.solve.launch import option_mark

    vehicles = list(dict.fromkeys(option["vehicle"] for site in found["sites"] for option in site["vehicles"]))
    lines = ["Most payload in kg, by site and rocket (public estimates)",
             f"  {'site':<16}{'liftoff, UTC':<18}" + "".join(f"{name:>14}" for name in vehicles)]
    for site in found["sites"]:
        if site["problem"]:
            lines.append(f"  {site['site']:<16}{site['problem']}")
        for liftoff in dict.fromkeys(option["liftoff"] for option in site["vehicles"]):
            cells = {option["vehicle"]: option for option in site["vehicles"] if option["liftoff"] == liftoff}
            texts = [option_mark(cells[name], payload_kg) if name in cells else "" for name in vehicles]
            lines.append(f"  {site['site']:<16}{liftoff[:16].replace('T', ' '):<18}"
                         + "".join(f"{text:>14}" for text in texts))
    return "\n".join([*lines, "", "  no figure: outside the public table. *: does not work"
                      + (", or cannot lift that much" if payload_kg else "") + "; --json says why.",
                      "  The payload tables do not know the site, so they differ between sites only through C3."])


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
    solve = sub.add_parser("solve", help="answer one trajectory question: solve it, check it, keep it. No LLM")
    solve_sub = solve.add_subparsers(dest="solve_command", required=True)
    tour = solve_sub.add_parser(
        "tour", help="cheapest route past a list of planets, flown again numerically and written as a 3D scene")
    tour.add_argument("question", nargs="?", default=None, metavar="QUESTION",
                      help="JSON file, JSON text, - for stdin, or the directory of an earlier answer; "
                           "the flags below replace its fields")
    tour.add_argument("--planets", default=None, metavar="LIST",
                      help="launch planet, flybys and target in order, e.g. earth,venus,venus,earth,jupiter")
    tour.add_argument("--launch-from", default=None, metavar="DATE", help="first launch day, YYYY-MM-DD")
    tour.add_argument("--launch-to", default=None, metavar="DATE", help="last launch day, YYYY-MM-DD")
    tour.add_argument("--leg-days", nargs="+", default=None, metavar="LEG",
                      help="SHORTEST:LONGEST in days for each leg, or auto (default: from the Hohmann transfer)")
    tour.add_argument("--max-days", type=float, default=None, metavar="DAYS", help="longest flight time in total")
    tour.add_argument("--flyby-altitude", nargs="+", default=None, metavar="KM",
                      help="lowest altitude for each flyby, or auto")
    tour.add_argument("--arrival-orbit", nargs=2, type=float, default=None, metavar=("LOW_KM", "HIGH_KM"),
                      help="lowest and highest altitude of the orbit to enter (default: like a real mission's)")
    tour.add_argument("--effort", default=None, choices=["quick", "normal", "thorough"],
                      help="how many independent searches: 8, 32 or 192 (default normal)")
    tour.add_argument("-o", "--output", default=None, metavar="DIR",
                      help="directory of the answer (default: runs/ and a name made from the question). "
                           "A finished answer is shown again and an interrupted one goes on")
    tour.add_argument("--solver", default=None, metavar="FILE",
                      help="Python source with solve(problem), run in a sandbox (default: differential evolution)")
    tour.add_argument("--workers", type=int, default=None, metavar="N",
                      help="searches at the same time (default: one less than the processors)")
    tour.add_argument("--json", action="store_true", help="print the answer as JSON")
    tour.set_defaults(handler=_cmd_solve)
    launch = solve_sub.add_parser(
        "launch", help="launch a finished tour from a real site, or compare every site and rocket for it")
    launch.add_argument("directory", metavar="DIR", help="directory of a finished answer that starts at Earth")
    launch.add_argument("--site", default=None, metavar="SITE",
                        help="launch site, e.g. wenchang. Without a site and a vehicle, all are compared")
    launch.add_argument("--vehicle", default=None, metavar="ROCKET", help="rocket, e.g. long-march-5")
    launch.add_argument("--payload-kg", type=float, default=None, metavar="KG", help="spacecraft mass at separation")
    launch.add_argument("--isp", type=float, default=None, metavar="S",
                        help="specific impulse of the spacecraft's own engine (default 320, an assumption)")
    launch.add_argument("--json", action="store_true", help="print the result as JSON")
    launch.set_defaults(handler=_cmd_launch)
    ascent = solve_sub.add_parser(
        "ascent", help="fly the ascent of a planned launch and start the route from the orbit it reached")
    ascent.add_argument("directory", metavar="DIR", help="directory of an answer with a launch that works")
    ascent.add_argument("--launch", default=None, metavar="NAME",
                        help="name of the launch in DIR/launches (default: the one planned last)")
    ascent.add_argument("--generations", type=int, default=None, metavar="N",
                        help="search effort, 48 simulated ascents each (default 60). 15 are too few, and more than 60 "
                             "may leave more propellant for the escape burn")
    ascent.add_argument("--workers", type=int, default=None, metavar="N",
                        help="simulations at the same time (default: one less than the processors, at most 8)")
    ascent.add_argument("--json", action="store_true", help="print the result as JSON")
    ascent.set_defaults(handler=_cmd_ascent)
    reliability = solve_sub.add_parser(
        "reliability", help="fly a finished tour many times with launch, burn and navigation errors: how often it "
                            "works and how much propellant the corrections need")
    reliability.add_argument("directory", metavar="DIR", help="directory of a finished answer. Its newest launch and "
                                                              "ascent count if they work")
    reliability.add_argument("--reserve", type=float, default=None, metavar="M/S",
                             help="delta-v that the spacecraft keeps for corrections (default 100, an assumption)")
    reliability.add_argument("--samples", type=int, default=None, metavar="N", help="flights (default 1000)")
    reliability.add_argument("--seed", type=int, default=None, metavar="N",
                             help="another number draws other errors (default 1)")
    reliability.add_argument("--json", action="store_true", help="print the result as JSON")
    reliability.set_defaults(handler=_cmd_reliability)
    arrival = solve_sub.add_parser(
        "arrival", help="fly the arrival of a finished tour: approach, a burn that takes time, and the orbit")
    arrival.add_argument("directory", metavar="DIR", help="directory of a finished answer. Its newest launch and "
                                                          "ascent count if they work")
    arrival.add_argument("--mass-kg", type=float, default=None, metavar="KG",
                         help="mass before the arrival (default: what the planned launch leaves)")
    arrival.add_argument("--thrust", type=float, default=None, metavar="N",
                         help="thrust of the engine in newtons (default 1000, an assumption)")
    arrival.add_argument("--isp", type=float, default=None, metavar="S",
                         help="its specific impulse (default: that of the launch, or 320)")
    arrival.add_argument("--engine", default=None, metavar="KEY",
                         help="packaged spacecraft engine key (e.g. r-4d-11, leros-1b, s400-12, mr-107n)")
    arrival.add_argument("--engine-count", type=int, default=1, metavar="N",
                         help="number of identical --engine thrusters fired together (default 1)")
    arrival.add_argument("--inclination", type=float, default=None, metavar="DEG",
                         help="of the orbit against the planet's equator (default: the smallest that can be reached)")
    arrival.add_argument("--json", action="store_true", help="print the result as JSON")
    arrival.set_defaults(handler=_cmd_arrival)
    orbit = solve_sub.add_parser(
        "orbit", help="launch into an orbit around Earth: search the ascent, fly it, check it and show it in 3D")
    orbit.add_argument("--site", required=True, metavar="SITE", help="launch site, e.g. cape-canaveral")
    orbit.add_argument("--vehicle", required=True, metavar="ROCKET",
                       help="falcon-9, starship, a packaged vehicle such as synthetic_two_stage, or a vehicle file")
    orbit.add_argument("--orbit", required=True, metavar="LOWxHIGH@INC",
                       help="altitudes in km and inclination in degrees, e.g. 200x200@51.6. The upper stage burns "
                            "once, so a high circle may be out of reach")
    orbit.add_argument("--date", required=True, metavar="DATE", help="liftoff, UTC, e.g. 2026-11-10 or with a time")
    orbit.add_argument("--payload-kg", type=float, default=None, metavar="KG",
                       help="payload to lift with the most propellant left (default: three searches for the most "
                            "payload)")
    orbit.add_argument("-o", "--output", default=None, metavar="DIR",
                       help="directory of the result (default: runs/ and a name made from the request)")
    orbit.add_argument("--generations", type=int, default=None, metavar="N",
                       help="search effort, 48 simulated ascents each (default 60). 15 are too few")
    orbit.add_argument("--workers", type=int, default=None, metavar="N",
                       help="simulations at the same time (default: one less than the processors, at most 8)")
    orbit.add_argument("--json", action="store_true", help="print the result as JSON")
    orbit.set_defaults(handler=_cmd_orbit)
