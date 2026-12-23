"""``flight``: the Flight Lab commands."""
from __future__ import annotations

import json
from pathlib import Path


def _cmd_flight(args):
    """`orbitopt flight ...`: the Flight Lab tools (orbitopt.flightlab) --
    readable pass/fail or a written scene JSON, no compute stack, no GUI
    imports (orbitopt.flightlab.scene_export builds the scene itself).
    `orbitopt flight validate <target.yaml|run_dir>`: the contract check
    (orbitopt.flightlab.contract). `orbitopt flight export-target`: build a
    FlightTarget YAML (FL-003). `orbitopt flight simulate`: Gate B (FL-006)
    -- ascend, check, re-fly, honest verdict. `orbitopt flight optimize`:
    FL-202 -- pygmo ascent optimization, best flight written as a run +
    optimization.json (conda-forge pygmo only)."""
    if getattr(args, "flight_command", None) == "simulate":
        _cmd_flight_simulate(args)
        return
    if getattr(args, "flight_command", None) == "montecarlo":
        _cmd_flight_montecarlo(args)
        return
    if getattr(args, "flight_command", None) == "mission":
        _cmd_flight_mission(args)
        return
    if getattr(args, "flight_command", None) == "optimize":
        _cmd_flight_optimize(args)
        return
    if args.flight_command == "to-scene":
        return _cmd_flight_to_scene(args)
    if getattr(args, "flight_command", None) == "export-target":
        _cmd_flight_export_target(args)
        return

    import jsonschema

    from orbitopt.flightlab.contract import validate_path

    try:
        summary = validate_path(args.path)
    except (jsonschema.ValidationError, ValueError) as exc:
        print(f"INVALID: {args.path}\n  {exc}")
        raise SystemExit(1) from None
    print(f"OK: {summary}")


def _cmd_flight_export_target(args):
    """`orbitopt flight export-target --site <id> --orbit <peri_km>x<apo_km>@<inc_deg>
    [--raan <deg>] (--date <UTC> | --window <UTC>[/days]) -o target.yaml`:
    the CLI front of orbitopt.flightlab.target_export.build_target -- a
    readable error + exit 1 on an unknown site, an infeasible inclination or
    an empty launch-window search, never a traceback."""
    import jsonschema

    from orbitopt.flightlab.contract import target_digest
    from orbitopt.flightlab.target_export import build_target, parse_orbit_spec, parse_window_spec, save_target

    if args.date is not None:
        anchor, window_days = args.date, None
    else:
        anchor, window_days = parse_window_spec(args.window)
    try:
        peri_m, apo_m, inc = parse_orbit_spec(args.orbit)
        kw = {} if window_days is None else {"window_days": window_days}
        target = build_target(args.site, peri_m, apo_m, inc, raan_deg=args.raan,
                              date_utc=anchor, **kw)
        save_target(target, args.output)
    except KeyError as exc:
        print(f"ERROR: {exc.args[0] if exc.args else exc}")  # KeyError repr would wrap the message in quotes
        raise SystemExit(1) from None
    except (ValueError, jsonschema.ValidationError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1) from None
    raan_note = (f", RAAN {target.target_orbit.raan_deg:g} deg"
                 if target.target_orbit.raan_deg is not None else ", RAAN unconstrained")
    print(f"wrote {args.output}: {target.mission.id} @ {target.mission.epoch_utc} "
          f"(site {target.launch_site.name}{raan_note})")
    print("validated against flight-target-1.0.json before writing "
          f"(digest {target_digest(target.to_dict())[:12]}...)")


def _cmd_flight_to_scene(args):
    """`orbitopt flight to-scene <run_dir> -o scene.json`: the FL-005 scene
    importer -- a FlightResult run dir becomes a scene-1.0 JSON that
    `orbitopt view` (or Mission Control) opens as a multi-body Earth scene.
    A run that fails the contract (or carries a frame outside the FL-002
    frame bridge's reach) is rejected and no file is written: never render a
    suspect run."""
    import jsonschema

    from orbitopt.flightlab.contract import read_run
    from orbitopt.flightlab.replay_context import replay_mission_scenario
    from orbitopt.flightlab.scene_export import run_to_scene

    try:
        run = read_run(args.run_dir)
        sidecar = Path(args.run_dir) / "rendezvous.json"
        rendezvous = None
        if sidecar.exists():  # E12-06 studio run: sidecar events/markers into the scene
            try:
                rendezvous = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rendezvous = None
        sidecar = Path(args.run_dir) / "gnc.json"
        gnc = None
        if sidecar.exists():  # E13-08 studio run: sidecar events/ellipsoids into the scene
            try:
                doc = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                doc = None
            gnc = doc if isinstance(doc, dict) and doc.get("schema_version") == "gnc-studio-1.0" else None
        scene = run_to_scene(run, earth_texture=not args.no_earth_texture,
                             mission_scenario=replay_mission_scenario(run),
                             rendezvous=rendezvous, gnc=gnc)
    except (jsonschema.ValidationError, ValueError) as exc:
        print(f"REJECTED: {args.run_dir}\n  {exc}")
        raise SystemExit(1) from None
    except ImportError as exc:
        # A non-GCRS track (e.g. LAUNCH_ECI) needs the FL-002 frame bridge,
        # whose numpy/astropy dependencies a base install does not carry.
        print(f"ERROR: {args.run_dir} has a track that needs the flightlab frame bridge "
              f"to convert to GCRS, but its optional dependency is missing ({exc}). "
              "Install numpy and astropy (or use the conda env), or export an all-GCRS run.")
        raise SystemExit(1) from None
    out = args.output or f"{scene['flightRun']['runId']}.json"
    with open(out, "w") as handle:
        json.dump(scene, handle, indent=2)
    n_bodies = len(scene["bodies"]) - 1  # the Earth is not a run body
    n_events = len(scene["timeline"].get("events", []))
    print(f"wrote {out}: {n_bodies} bodies, {n_events} events "
          f"(open with: orbitopt view {out})")


def _flight_mission_backend_arg(value):
    """``flight mission --backend`` resolver (E1-01, task #250): canonical
    backend identities, case-insensitive, plus ``BOTH``; the historical
    ``3DOF``/``6DOF`` spellings keep working as deprecated aliases that
    resolve inside THIS entry point only."""
    import argparse

    from orbitopt.flightlab.backends import canonical_backend
    from orbitopt.flightlab.sixdof.mission_output import BACKEND_3DOF, BACKEND_6DOF
    if str(value).strip().upper() == "BOTH":
        return "BOTH"
    try:
        return canonical_backend(
            value, aliases={"3dof": BACKEND_3DOF, "6dof": BACKEND_6DOF},
            allowed=(BACKEND_3DOF, BACKEND_6DOF))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _flight_simulate_backend_arg(value):
    """``flight simulate --backend`` resolver (E1-01, task #250): the
    canonical identities of the Gate-B entry point (``opentsiolkovsky``,
    ``jsbsim``), case-insensitive; ``3DOF``/``6DOF`` resolve here -- and only
    here -- to exactly those two."""
    import argparse

    from orbitopt.flightlab.backends import (
        BACKEND_JSBSIM,
        BACKEND_OPENTSIOLOVSKY,
        canonical_backend,
    )
    try:
        return canonical_backend(
            value, aliases={"3dof": BACKEND_OPENTSIOLOVSKY, "6dof": BACKEND_JSBSIM},
            allowed=(BACKEND_OPENTSIOLOVSKY, BACKEND_JSBSIM))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _cmd_flight_mission(args):
    """`orbitopt flight mission --backend native-pointmass|native-rigidbody|BOTH
    -o runs/<id>`: F-07
    (task #232) on the native plant -- fly the packaged two-stage mission on
    the selected backend(s) and write the standard output bundle: a
    FlightResult v1 run directory per backend (M-01 ``handoff.json``,
    verification-report-1.0 and Mission Control scene beside it), and, for
    ``BOTH``, the automatically generated native point-mass vs rigid-body
    comparison report.
    Illustrative native-plant physics -- the same study as
    ``benchmarks/bench_fl607_mission_outputs.py``, printed, not asserted."""
    from orbitopt.flightlab.sixdof.mission_output import (
        BACKENDS as _MISSION_BACKENDS,
        run_mission, write_mission_outputs, write_mission_pair,
    )

    scene = not args.no_scene
    if args.backend == "BOTH":
        result = write_mission_pair(out_dir=args.output, scene=scene)
        for backend in _MISSION_BACKENDS:
            paths = result[backend]
            print(f"{backend}: run dir {paths['run_dir']} (scene: "
                  f"{'scene.json' if scene else 'skipped'})")
        report = result["comparison"]
        status = report["status"]["result"]
        print(f"comparison: {result['comparison_path']} [{status}]")
        raise SystemExit(0 if status == "passed" else 1)
    mission = run_mission(backend=args.backend)
    paths = write_mission_outputs(mission, f"{args.output}/{args.backend}",
                                  scene=scene)
    n_fail = sum(1 for c in mission.checks if not c.passed)
    print(f"{args.backend}: run dir {paths['run_dir']}, handoff "
          f"{paths['handoff'].name}, report {paths['report'].name}"
          f"{', scene ' + paths['scene'].name if scene else ''} "
          f"({len(mission.checks) - n_fail}/{len(mission.checks)} checks passed)")
    raise SystemExit(0 if n_fail == 0 else 1)


def _cmd_flight_simulate(args):
    """`orbitopt flight simulate <target.yaml> --vehicle <v.yaml> -o runs/<id>
    [--scene]`: the Gate-B pipeline (FL-006) -- OpenTsiolkovsky ascent,
    mission-constraint checks, tudatpy insertion re-fly -- printing the three
    independent verdicts and every failing reason code. The exit code reports
    pipeline health (0 = a run was produced and verified, whatever the
    verdict; 1 = it could not be produced), never the verdict itself: an
    honest red verdict exits 0. `--no-refly` skips the physics re-fly
    (physics_verified then stays "not assessed")."""
    from pathlib import Path

    import jsonschema

    from orbitopt.flightlab.contract import load_target
    from orbitopt.flightlab.simulate import simulate

    try:
        target = load_target(args.target)
        run = simulate(target, Path(args.vehicle), Path(args.output),
                       refly=not args.no_refly, timeout_s=args.timeout,
                       backend=getattr(args, "backend", "opentsiolkovsky"))
    except (OSError, ValueError, KeyError, RuntimeError, jsonschema.ValidationError) as exc:
        # RuntimeError covers OTBinaryMissingError and every adapter subprocess failure
        print(f"ERROR: {exc}")
        raise SystemExit(1) from None
    # The vehicle beside the run, as the Designer saves it: Flight Lab's
    # Compare view reads its inputs (stages, payload) from there, and a CLI
    # run without it compared as "inputs not recorded".
    vehicle_copy = Path(args.output) / "vehicle.yaml"
    if not vehicle_copy.exists():
        import shutil

        shutil.copyfile(args.vehicle, vehicle_copy)

    def word(v):
        return "not assessed" if v is None else ("PASSED" if v else "FAILED")

    v = run.verification
    print(f"run {run.run_id} -> {args.output}")
    print(f"  optimizer_converged:        {word(v.optimizer_converged)}"
          "  (E1 flies a hand-tuned program; no optimizer ran)")
    print(f"  backend_self_check:         {word(v.backend_self_check)}"
          "  (the backend vouching for its own output)")
    print(f"  physics_verified:           {word(v.physics_verified)}"
          "  (independent re-fly only)")
    print(f"  mission_constraints_passed: {word(v.mission_constraints_passed)}")
    gate = next((c for c in v.checks if c.id == "recovery-landing"), None)
    if gate is not None:
        print(f"  recovery (FL-304):              {'LANDED' if gate.passed else 'NOT LANDED'}"
              + (f" [{gate.reason_code}]" if gate.reason_code else ""))
    for c in v.checks:
        if not c.passed:
            value = "-" if c.value is None else f"{c.value:.6g} {c.unit}".strip()
            limit = "-" if c.limit is None else f"{c.limit:.6g} {c.unit}".strip()
            tag = "SKIP" if c.id.endswith("-not-assessed") else "FAIL"
            print(f"  {tag} {c.id}: {value} vs limit {limit}"
                  + (f" [{c.reason_code}]" if c.reason_code else ""))
    if args.scene:
        from orbitopt.flightlab.scene_export import run_to_scene

        scene = run_to_scene(run)
        scene_path = Path(args.output) / "scene.json"
        scene_path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
        print(f"  scene: {scene_path} ({len(scene['bodies'])} bodies "
              "-- open with: orbitopt view that file)")


def _cmd_flight_montecarlo(args):
    """`orbitopt flight montecarlo <target.yaml> --vehicle <v.yaml> -n N
    --seed S [-o montecarlo.json] [--jobs J] [--uncertainty unc.yaml]`:
    FL-304 -- fly the ascent once, then re-plan and re-fly ``n`` dispersed
    recovery samples (R-04 sources: wind, atmosphere density, thrust, Isp,
    drag, separation state) in a process pool, printing the success rate,
    the reason-code histogram and the landing dispersion. Deterministic per
    seed: the same seed and setup write a byte-identical JSON regardless of
    ``--jobs``. ``--uncertainty`` declares the perturbation distributions
    per source (YAML/JSON, see orbitopt.flightlab.recovery.uncertainty);
    without it the vehicle file's uncertainty tags and the class defaults
    stand. The report also carries the R-06 statistics: failure classes, a
    Wilson confidence interval on the success rate and a per-source
    sensitivity; ``--solo-sensitivity`` adds the one-at-a-time marginal
    reading. ``--capture-tracks N`` (R-07) also records each sample's flown
    booster track, down-sampled to at most N site-ENU rows, for the
    dispersion-envelope plots (orbitopt.flightlab.recovery.envelope).
    Determinism covers all of it: the same seed and setup write a
    byte-identical JSON regardless of ``--jobs``. Exit code reports pipeline
    health, like `flight simulate`."""
    from pathlib import Path

    import jsonschema

    from orbitopt.flightlab.contract import load_target
    from orbitopt.flightlab.recovery.montecarlo import run_monte_carlo
    from orbitopt.flightlab.simulate import simulate

    out = Path(args.out)
    ascent_dir = Path(args.ascent_run_dir) if args.ascent_run_dir else out.with_suffix(".ascent")
    uncertainty = Path(args.uncertainty) if args.uncertainty else None
    try:
        target = load_target(args.target)
        ascent = simulate(target, Path(args.vehicle), ascent_dir,
                          refly=not args.no_refly, timeout_s=args.timeout,
                          run_recovery=False)
        mc = run_monte_carlo(target, Path(args.vehicle), ascent,
                             uncertainty=uncertainty,
                             seed=args.seed, n=args.n, workers=args.jobs,
                             solo_sensitivity=args.solo_sensitivity,
                             capture_tracks=args.capture_tracks,
                             out_path=out)
    except (OSError, ValueError, KeyError, RuntimeError, jsonschema.ValidationError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1) from None

    print(f"montecarlo: n={mc.n} seed={mc.seed} -> {out}")
    if uncertainty is not None:
        active = sorted(k for k, v in mc.uncertainty.items()
                        if isinstance(v, dict) and v.get("enabled"))
        print(f"  uncertainty: {uncertainty.name}: " + ", ".join(active))
    ci = (mc.statistics or {}).get("success_rate_ci") or {}
    ci_txt = (f"  [{ci['lower']:.3f}, {ci['upper']:.3f}] "
              f"{ci['confidence_level']:.0%} {ci['method'].replace('_', ' ')}"
              if ci else "")
    print(f"  success_rate: {mc.success_rate:.3f} "
          f"({sum(1 for s in mc.samples if s.get('outcome') == 'landed')}/{mc.n} landed in limits)"
          f"{ci_txt}")
    for code, count in mc.reason_histogram.items():
        print(f"  {count:>4}  {code}")
    classes = ((mc.statistics or {}).get("failure_classes") or {})
    live = [(c, k) for c, k in (classes.get("classes") or {}).items() if k]
    if live:
        print("  failure classes: "
              + ", ".join(f"{c} {k}" for c, k in live))
    sens = (mc.statistics or {}).get("sensitivity") or {}
    if sens.get("ranking"):
        print("  sensitivity (|perturbation| vs failure): " + ", ".join(
            f"{name} r={sens['sources'][name]['rank_correlation']:+.2f}"
            for name in sens["ranking"]))
    solo = (mc.statistics or {}).get("solo_sensitivity") or {}
    for name, entry in (solo.get("sources") or {}).items():
        print(f"  solo {name}: success_rate {entry['success_rate']:.3f} "
              f"[{entry['ci']['lower']:.3f}, {entry['ci']['upper']:.3f}] "
              f"(delta {entry['delta_vs_baseline']:+.3f})")
    ell = mc.ellipse
    if ell.get("state") == "assessed":
        print(f"  ellipse (1-sigma, site ENU): along {ell['sigma_along_m']:.1f} m x "
              f"cross {ell['sigma_cross_m']:.1f} m @ {ell['bearing_deg']:.1f} deg "
              f"(mean {ell['mean_east_m']:+.1f} E {ell['mean_north_m']:+.1f} N, n={ell['n']})")
    else:
        print(f"  ellipse: {ell['state']} (n={ell.get('n', 0)})")
    for key, st in mc.landing_stats.items():
        if st.get("n"):
            print(f"  {key}: p50 {st['p50']:.3g}  p95 {st['p95']:.3g} (n={st['n']})")


def _cmd_flight_optimize(args):
    """`orbitopt flight optimize <target.yaml> [--vehicle <v.yaml>] -o runs/<id>`:
    the FL-202 ascent optimization loop (pygmo, conda-forge only) -- global
    search over the FL-201 parametric ascent, SLSQP local refinement, and the
    winner re-flown through the Gate-B pipeline. Prints the same three
    independent verdicts as `flight simulate` plus the convergence report
    written to `<RUN_DIR>/optimization.json`. Exit code: 0 when a run was
    produced (whatever the verdict), 1 when nothing flyable came out or the
    compute stack is missing -- always with an actionable message, never a
    traceback."""
    from pathlib import Path

    import jsonschema

    from orbitopt.flightlab.contract import load_target
    from orbitopt.flightlab.optimize.run import OptimizeAbort, optimize_ascent
    from orbitopt.flightlab.vehicle_source import resolve_vehicle_path

    try:
        target = load_target(args.target)
        vehicle = resolve_vehicle_path(args.vehicle, target, args.target)
    except (OSError, ValueError, KeyError, jsonschema.ValidationError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1) from None
    try:
        result = optimize_ascent(
            target, vehicle, Path(args.output), target_path=args.target,
            objective=args.objective, payload_kg=args.payload_kg,
            seed=args.seed, algorithm=args.algorithm,
            generations=args.generations, population=args.population,
            workers=args.workers or None, local=not args.no_local,
            refly=not args.no_refly, timeout_s=args.timeout,
            derive_window=not args.fixed_epoch, window_days=args.window_days,
            sensitivity_offsets_s=tuple(args.sensitivity_offsets))
    except OptimizeAbort as exc:
        print(f"ERROR: {exc}")
        for code in exc.reason_codes:
            print(f"  {code}")
        raise SystemExit(1) from None
    except (RuntimeError, OSError, ValueError, KeyError,
            jsonschema.ValidationError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1) from None

    run = result["run"]
    best = result["best_fitness"]

    def word(v):
        return "not assessed" if v is None else ("PASSED" if v else "FAILED")

    v = run.verification
    print(f"run {run.run_id} -> {args.output}")
    print(f"  optimizer_converged:        {word(v.optimizer_converged)}"
          f"  ({result['status']})")
    print(f"  backend_self_check:         {word(v.backend_self_check)}"
          "  (the backend vouching for its own output)")
    print(f"  physics_verified:           {word(v.physics_verified)}"
          "  (independent re-fly only)")
    print(f"  mission_constraints_passed: {word(v.mission_constraints_passed)}")
    print(f"  objective {result['objective']}: {-best['objective']:.6g} kg"
          f"  [{result['algorithm']['global']}, {result['evaluations']} "
          f"evaluations, local: {result['algorithm']['local']}]")
    raan = result.get("raan")
    if raan:
        print(f"  raan (GCRS):                {raan['achieved_raan_deg']:.3f} deg vs "
              f"{raan['target_raan_deg']:.3f} deg, error {raan['error_deg']:+.3f} deg "
              f"(tolerance {raan['tolerance_deg']:g} deg): {word(raan['passed'])}")
        for row in raan.get("window_sensitivity", ()):
            print(f"    liftoff {row['liftoff_offset_s']:+g} s "
                  f"({row['liftoff_epoch_utc']}): RAAN {row['achieved_raan_deg']:.3f} deg, "
                  f"error {row['error_deg']:+.3f} deg "
                  f"{'PASS' if row['passed_within_tolerance'] else 'FAIL'}")
    for code in result["reason_codes"]:
        print(f"  {code}")
    for c in v.checks:
        if not c.passed:
            value = "-" if c.value is None else f"{c.value:.6g} {c.unit}".strip()
            limit = "-" if c.limit is None else f"{c.limit:.6g} {c.unit}".strip()
            tag = "SKIP" if c.id.endswith("-not-assessed") else "FAIL"
            print(f"  {tag} {c.id}: {value} vs limit {limit}"
                  + (f" [{c.reason_code}]" if c.reason_code else ""))
    print(f"  report: {Path(args.output) / 'optimization.json'}")


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
    flight = sub.add_parser("flight", help="Flight Lab contract tools (FlightTarget / FlightResult)")
    flight_sub = flight.add_subparsers(dest="flight_command", required=True)
    flight_validate = flight_sub.add_parser(
        "validate", help="schema-check a flight target YAML or a FlightResult run directory (no compute)")
    flight_validate.add_argument("path",
                                 help="a FlightTarget YAML/JSON file, or a run dir (manifest.json + trajectories/)")
    flight_export = flight_sub.add_parser(
        "export-target",
        help="build a schema-valid FlightTarget YAML from a launch site, an orbit spec and a window (FL-003)")
    flight_export.add_argument("--site", required=True, metavar="ID",
                               help="launch-site id from orbitopt's site database "
                                    "(cape-canaveral, vandenberg, starbase, kourou, jiuquan, wenchang, baikonur)")
    flight_export.add_argument("--orbit", required=True, metavar="PERIxAPO@INC",
                               help="target orbit: <peri_km>x<apo_km>@<inclination_deg>, e.g. 400x400@51.6")
    flight_export.add_argument("--raan", type=float, default=None, metavar="DEG",
                               help="constrain the target RAAN [deg]; the epoch becomes the first in-plane "
                                    "node pass (J2 regression included) inside the search window")
    flight_when = flight_export.add_mutually_exclusive_group(required=True)
    flight_when.add_argument("--date", metavar="UTC",
                             help="earliest-liftoff anchor, e.g. 2026-11-10 or 2026-11-10T12:00:00Z")
    flight_when.add_argument("--window", metavar="UTC[/DAYS]",
                             help="same anchor with an explicit node-search window in days, e.g. 2026-11-10/5")
    flight_export.add_argument("-o", "--output", required=True, metavar="PATH",
                               help="output FlightTarget YAML path (written only after schema validation)")
    flight_scene = flight_sub.add_parser(
        "to-scene", help="convert a FlightResult run dir to a scene JSON (opens with `orbitopt view`)")
    flight_scene.add_argument("run_dir", help="a run dir (manifest.json + trajectories/)")
    flight_scene.add_argument("-o", "--output", help="output scene JSON path (default: <run_id>.json)")
    flight_scene.add_argument("--no-earth-texture", action="store_true",
                              help="draw Earth as a point marker instead of the textured globe")
    flight_mission = flight_sub.add_parser(
        "mission",
        help="F-07: fly the packaged two-stage mission on the native plant with a "
             "selectable backend and write the standard outputs (FlightResult v1 "
             "run dir, M-01 handoff.json, verification-report-1.0, Mission Control "
             "scene; with BOTH also the auto-generated native point-mass vs "
             "rigid-body comparison report)")
    flight_mission.add_argument("--backend", type=_flight_mission_backend_arg,
                                default="BOTH",
                                help="ascent physics for this mission, by canonical "
                                     "backend identity (E1-01): 'native-pointmass' "
                                     "twin, 'native-rigidbody' closed-loop, or 'BOTH' "
                                     "(default) to fly both and generate the "
                                     "comparison report")
    flight_mission.add_argument("-o", "--output", default="runs/f07-mission", metavar="DIR",
                                help="output directory (default runs/f07-mission)")
    flight_mission.add_argument("--no-scene", action="store_true",
                               help="skip the scene.json export")
    flight_sim = flight_sub.add_parser(
        "simulate",
        help="Gate B (FL-006): fly a FlightTarget with a vehicle file, verify constraints "
             "and re-fly the insertion orbit with tudatpy (needs the OpenTsiolkovsky "
             "binary; --backend jsbsim flies a JSBSim scenario config instead)")
    flight_sim.add_argument("target", help="a FlightTarget YAML (see `flight export-target`)")
    flight_sim.add_argument("--vehicle", required=True, metavar="PATH",
                            help="flightlab vehicle YAML (OT stage configs + attitude "
                                 "program); with --backend jsbsim: a 6-DOF scenario "
                                 "config (see orbitopt/data/flightlab/sixdof/)")
    flight_sim.add_argument("--backend", type=_flight_simulate_backend_arg,
                            default="opentsiolkovsky",
                            help="ascent physics, by canonical backend identity "
                                 "(E1-01): 'opentsiolkovsky' (default) or "
                                 "'jsbsim' (pip install orbitopt[sixdof]; the "
                                 "recovery chain does not run for this backend; "
                                 "independent insertion re-fly needs tudatpy and "
                                 "the frame bridge); the legacy '3DOF'/"
                                 "'6DOF' spellings still resolve here)")
    flight_sim.add_argument("-o", "--output", required=True, metavar="RUN_DIR",
                            help="output run directory (FlightResult v1)")
    flight_sim.add_argument("--scene", action="store_true",
                            help="also write <RUN_DIR>/scene.json (FL-005; opens with `orbitopt view`)")
    flight_sim.add_argument("--no-refly", action="store_true",
                            help="skip the tudatpy insertion re-fly (physics_verified stays not-assessed)")
    flight_sim.add_argument("--timeout", type=float, default=300.0, metavar="S",
                            help="OpenTsiolkovsky subprocess timeout [s] (default 300)")
    flight_mc = flight_sub.add_parser(
        "montecarlo",
        help="FL-304: Monte-carlo the booster recovery of a flight target "
             "(ascent once, then n dispersed closed-loop recovery samples; "
             "needs the OpenTsiolkovsky binary)")
    flight_mc.add_argument("target", help="a FlightTarget YAML (see `flight export-target`)")
    flight_mc.add_argument("--vehicle", required=True, metavar="PATH",
                           help="flightlab vehicle YAML (OT stage configs + booster section)")
    flight_mc.add_argument("-n", type=int, default=8, metavar="N",
                           help="number of samples (default 8)")
    flight_mc.add_argument("--seed", type=int, default=1, metavar="S",
                           help="master seed; the statistics are byte-reproducible per seed (default 1)")
    flight_mc.add_argument("--jobs", type=int, default=1, metavar="J",
                           help="process-pool width (default 1 = in-process serial)")
    flight_mc.add_argument("--uncertainty", default=None, metavar="PATH",
                           help="R-04 uncertainty config YAML/JSON: per-source "
                                "perturbation distributions and switches (wind / "
                                "density / thrust / Isp / drag / initial_state); "
                                "default: vehicle-file tags + class defaults")
    flight_mc.add_argument("-o", "--out", default="montecarlo.json", metavar="PATH",
                           help="output JSON path (default: montecarlo.json)")
    flight_mc.add_argument("--solo-sensitivity", action="store_true",
                           help="R-06: also re-fly every active perturbation "
                                "source alone (all others neutral) at the same "
                                "seed and n -- the marginal per-source "
                                "sensitivity reading (1 + n_active sample "
                                "passes instead of 1)")
    flight_mc.add_argument("--capture-tracks", type=int, default=None,
                           metavar="N",
                           help="R-07: record each sample's flown booster "
                                "track, down-sampled to at most N rows in the "
                                "site-ENU frame, for the dispersion-envelope "
                                "plots (orbitopt.flightlab.recovery.envelope)")
    flight_mc.add_argument("--ascent-run-dir", default=None, metavar="RUN_DIR",
                           help="where the (single) ascent run is written "
                                "(default: <out>.ascent/)")
    flight_mc.add_argument("--no-refly", action="store_true",
                           help="skip the tudatpy insertion re-fly of the ascent run")
    flight_mc.add_argument("--timeout", type=float, default=300.0, metavar="S",
                            help="OpenTsiolkovsky subprocess timeout [s] (default 300)")
    flight_opt = flight_sub.add_parser(
        "optimize",
        help="FL-202: optimize the parametric ascent toward a FlightTarget (pygmo; "
             "conda-forge only) and write the best flight as a run + optimization.json")
    flight_opt.add_argument("target", help="a FlightTarget YAML (see `flight export-target`)")
    flight_opt.add_argument("--vehicle", metavar="PATH", default=None,
                            help="vehicle YAML (default: resolve target.vehicle.source "
                                 "against the target dir, then package data)")
    flight_opt.add_argument("--objective", choices=("payload", "reserve", "booster_reserve"),
                            default="payload", help="objective to maximize (default payload)")
    flight_opt.add_argument("--payload-kg", type=float, default=0.0, metavar="KG",
                            help="fixed payload for the reserve objectives (default 0)")
    flight_opt.add_argument("--seed", type=int, default=42,
                            help="RNG seed -- fixed seed gives byte-identical results (default 42)")
    flight_opt.add_argument("-o", "--output", required=True, metavar="RUN_DIR",
                            help="output run directory (FlightResult v1 + optimization.json)")
    flight_opt.add_argument("--algorithm", choices=("cmaes", "pso_gen", "sade"), default="cmaes",
                            help="global search algorithm (default cmaes; sade is serial)")
    flight_opt.add_argument("--generations", type=int, default=60, metavar="G",
                            help="global search generations (default 60)")
    flight_opt.add_argument("--population", type=int, default=48, metavar="N",
                            help="population / swarm size (default 48)")
    flight_opt.add_argument("--workers", type=int, default=0, metavar="N",
                            help="parallel fitness processes (default: up to 8 cores)")
    flight_opt.add_argument("--no-local", action="store_true",
                            help="skip the SLSQP local refinement")
    flight_opt.add_argument("--no-refly", action="store_true",
                            help="skip the tudatpy insertion re-fly of the winner")
    flight_opt.add_argument("--timeout", type=float, default=300.0, metavar="S",
                            help="OpenTsiolkovsky subprocess timeout [s] (default 300)")
    flight_opt.add_argument("--window-days", type=float, default=14.0, metavar="D",
                            help="RAAN-constrained only: in-plane epoch search horizon "
                                 "[days] from the target epoch (default 14)")
    flight_opt.add_argument("--fixed-epoch", action="store_true",
                            help="RAAN-constrained only: fly the epoch the target file "
                                 "carries, do not derive the in-plane liftoff epoch (FL-203)")
    flight_opt.add_argument("--sensitivity-offsets", type=float, nargs="*",
                            default=[-60.0, 60.0], metavar="S",
                            help="RAAN-constrained only: liftoff offsets [s] the winner is "
                                 "re-flown at for the RAAN window-sensitivity report "
                                 "(default: -60 60; pass no values to skip)")
    flight.set_defaults(handler=_cmd_flight)
