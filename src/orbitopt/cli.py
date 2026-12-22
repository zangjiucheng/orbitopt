"""Command-line entry point for orbitopt -- launch the Mission Control app or
the single-scene 3D viewer directly, without going through examples/.

    orbitopt                    # Mission Control (the default)
    orbitopt app                # Mission Control
    orbitopt view               # single-scene viewer, solar system
    orbitopt view artemis2      # a built-in mission (see `orbitopt view --help`)
    orbitopt view scene.json    # any exported SceneData JSON file
    orbitopt view my_mission.yaml       # run (or load cached) a mission config, then view it
    orbitopt export goes -o goes.json   # cache a built-in mission's scene JSON
    orbitopt validate my_mission.yaml   # schema-check a mission config (no compute)
    orbitopt benchmarks                 # physics benchmarks vs public/analytic references (gate)
    orbitopt run my_mission.yaml        # run a mission config, write + verify its scene
    orbitopt launch-window kourou --inclination 51.64 --raan 100 --epoch 2026-11-08
                                        # daily launch windows (no compute stack)
    orbitopt flight validate target.yaml # schema-check a Flight Lab flight target ...
    orbitopt flight validate runs/run-1  # ... or a FlightResult run directory
    orbitopt flight export-target --site kourou --orbit 400x400@51.6 \
        --date 2026-11-10 -o target.yaml  # build a FlightTarget from site/orbit/window
    orbitopt flight to-scene runs/run-1 -o scene.json  # run dir -> viewer scene
    orbitopt launch --site kourou --vehicle synthetic_two_stage --orbit 400x400@51.6 \
        --date 2026-11-10 -o runs/launch   # M-04: window -> ascent optimization ->
                                        # injection verification, one command
    orbitopt agent compile --prompt-file p.txt -o problem.json --provider local --model qwen2.5:7b
    orbitopt optimization validate problem.json   # E14 IR check: digest, class, solvers
    orbitopt agent solve problem.json --max-iterations 20 --max-evaluations 4000 -o runs/exp-001
    orbitopt optimization verify runs/exp-001     # re-grade the sealed answer
    orbitopt agent replay runs/exp-001            # re-execute without any LLM call

The same commands work as ``python -m orbitopt ...``. Installed as the
``orbitopt`` and ``orbitopt-app`` console scripts (see pyproject.toml), so
after ``pip install -e .`` they are on PATH. The examples/ scripts remain as
annotated references; they are no longer the way to start the app.

Built-in and plugin missions both come from ``orbitopt.scenes.missions`` -- see that
module for how a third-party package adds its own without touching this file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from orbitopt.scenes.missions import list_missions
from orbitopt.scenes.scene_format import read_scene


_CONFIG_SUFFIXES = (".yaml", ".yml")


def resolve_scene(name: str) -> dict:
    """Return a SceneData dict for a registered mission id (built-in or a
    third-party plugin -- see orbitopt.scenes.missions), a mission config YAML
    path (see orbitopt.pipeline.mission_config), or a scene JSON file path."""
    from orbitopt.scenes.missions import get

    try:
        mission = get(name)
    except KeyError:
        if Path(name).suffix.lower() in _CONFIG_SUFFIXES:
            from orbitopt.pipeline.mission_config import cached_scene_from_config

            config = _load_and_validate_config(name)
            print(f"Computing the {config['mission']['id']!r} scene from {name} "
                  "(cached after the first run)...")
            return cached_scene_from_config(config)
        return read_scene(name)
    if mission.id != "solar-system":
        print(f"Loading the {mission.id!r} scene (precomputed or cached, else computed -- "
              "that can take minutes)...")
    from orbitopt.scenes.scene_cache import ENV_RECOMPUTE, pop_shipped_marker

    scene = mission.load()
    if pop_shipped_marker(scene) is not None:
        print(f"Note: this is the shipped precomputed {mission.id!r} scene, made by different orbitopt code. "
              f"Set {ENV_RECOMPUTE}={mission.id} to recompute it with yours.")
    return scene


def _cmd_app(_args):
    from orbitopt.viz.app import main as app_main
    app_main()


def _cmd_view(args):
    from orbitopt.viz.pv_viewer import show_scene
    show_scene(resolve_scene(args.scene))


def _cmd_export(args):
    scene = resolve_scene(args.scene)
    out = args.output or f"{args.scene}.json"
    with open(out, "w") as handle:
        json.dump(scene, handle, indent=2)
    print(f"wrote {out} ({len(scene.get('bodies', []))} bodies)")


def _cmd_missions(_args):
    missions = list_missions()
    width = max([16] + [len(m.id) for m in missions])  # a long plugin id must not break the column
    for mission in missions:
        print(f"{mission.id:<{width}} {mission.title}")


def _load_and_validate_config(path):
    """Shared by `validate`/`run`: parse+validate a mission config, printing
    a clean one-line error (not a traceback) on a schema/format mismatch --
    unlike the rest of this file, which lets exceptions surface raw, a
    readable pass/fail is the entire point of these two commands."""
    import jsonschema

    from orbitopt.pipeline.mission_config import load_mission_config

    try:
        return load_mission_config(path)
    except (jsonschema.ValidationError, ValueError) as exc:
        print(f"INVALID: {path}\n  {exc}")
        raise SystemExit(1) from None


def _cmd_validate(args):
    config = _load_and_validate_config(args.config)
    mission = config["mission"]
    print(f"OK: {mission['id']} (kind: {mission['kind']})")


def _cmd_run(args):
    from orbitopt.pipeline.pipeline import run_pipeline
    from orbitopt.verify.report import RESULT_PASSED, format_status, status_result

    config = _load_and_validate_config(args.config)
    if args.skip_verify:
        config.setdefault("verification", {})["enabled"] = False

    mission = config["mission"]
    print(f"Running {mission['id']!r} (kind: {mission['kind']})...")
    # The same unified pipeline (orbitopt.pipeline.pipeline) the GUI and Python API
    # use: MissionConfig -> Constraints -> Search -> Optimize -> Refine ->
    # Verify -> Export, writing the scene, its verification report (task
    # #137) and the standardized pipeline result next to each other.
    result = run_pipeline(config, write_outputs=True, scene_path=args.out)
    scene = result.scene
    print(f"wrote {result.outputs['scene_file']} ({len(scene.get('bodies', []))} bodies)")
    if "verification_report" in result.outputs:
        doc = result.verification_document()
        print(("" if status_result(doc["status"]) == RESULT_PASSED else "WARNING: ")
              + f"wrote verification report {result.outputs['verification_report']} "
              f"({format_status(doc['status'])})")
    print(f"wrote pipeline result {result.outputs['pipeline_result']}")
    print(result.summary())
    # build_from_config appends its verification summary as trailing
    # subtitle lines -- surface it here too, so a non-convergence WARNING
    # is visible in the terminal, not just in the scene the UI shows later.
    for line in scene.get("subtitle", "").splitlines():
        if line.startswith("High-fidelity verification") or line.startswith("Verification report"):
            bad = "DID NOT CONVERGE" in line or (
                line.startswith("Verification report") and ": PASSED (" not in line)
            print(("WARNING: " if bad else "") + line)
    # Verification Gate (task #171): a failed / not_checked / best-effort
    # export is never reported as a success -- make that impossible to miss.
    if result.warnings:
        bar = "!" * 78
        print(bar, *(f"WARNING: {w}" for w in result.warnings), bar, sep="\n")
    print("verification gate: " + ("SUCCESS -- exported candidate passed verification" if result.success
                                   else f"NOT SUCCESSFUL (verification: {result.gate.result})"))


def _cmd_launch_window(args):
    from orbitopt.launch import launch_windows as lw

    start = args.start or args.epoch
    if args.rla is not None or args.dla is not None:
        if args.rla is None or args.dla is None:
            raise SystemExit("--rla and --dla must be given together")
        windows = lw.asymptote_launch_windows(
            args.site, args.rla, args.dla, start, args.days, args.azimuth, args.step)
    else:
        if args.inclination is None:
            raise SystemExit("give --inclination (with --raan or --ltan), or --rla/--dla")
        if args.ltan is not None:
            plane = lw.sun_synchronous_plane(args.ltan, args.epoch, args.inclination)
        elif args.altitude_km is not None:
            plane = lw.OrbitPlane.from_altitude(args.inclination, args.raan, args.epoch, args.altitude_km)
        else:
            plane = lw.OrbitPlane(args.inclination, args.raan, lw.as_mjd2000(args.epoch))
        windows = lw.plane_launch_windows(
            args.site, plane, start, args.days, args.dogleg,
            respect_corridors=not args.ignore_corridors, azimuth_range_deg=args.azimuth,
            step_s=args.step)
    if args.json:
        print(json.dumps([w.to_dict() for w in windows], indent=2, ensure_ascii=False))
        return
    if windows:
        print(lw.format_windows(windows))
    else:
        print("no launch window in the requested interval")
    from orbitopt.data_provenance import format_data_sources
    from orbitopt.launch.launch_sites import get_launch_site

    # Windows depend on the site's location and (unless overridden on the
    # command line) its range-safety azimuth corridors.
    fields = ["location"]
    if args.azimuth is None and not (args.rla is None and args.ignore_corridors):
        fields.append("azimuth_corridors")
    print()
    print(format_data_sources(get_launch_site(args.site).data_sources(fields)))


def _cmd_launch(args):
    """M-04: the unified launch pipeline (orbitopt.mission.launch_pipeline) --
    window selection, ascent optimization and injection verification in one
    command; prints each stage, exits non-zero naming the reason when the
    pipeline does not reach an in-tolerance insertion."""
    import jsonschema

    from orbitopt.mission.launch_pipeline import (STATUS_OK,
                                                  run_launch_pipeline)

    try:
        result = run_launch_pipeline(
            site=args.site, orbit=args.orbit, vehicle=args.vehicle,
            date_utc=args.date, raan_deg=args.raan, window_days=args.window_days,
            out_dir=args.output, objective=args.objective,
            payload_kg=args.payload_kg, seed=args.seed, algorithm=args.algorithm,
            generations=args.generations, population=args.population,
            workers=args.workers or None, local=not args.no_local,
            refly=not args.no_refly, timeout_s=args.timeout)
    except (KeyError, ValueError, FileNotFoundError, RuntimeError,
            jsonschema.ValidationError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1) from None

    if result.window is not None:
        win = result.window.get("window") or {}
        print(f"window:  {result.window['mode']}, liftoff epoch "
              f"{result.window['liftoff_epoch_utc']}"
              + (f" (open {win.get('open_utc')} .. close {win.get('close_utc')}, "
                 f"azimuth {win.get('azimuth_optimal_deg')} deg, "
                 f"{win.get('direction')})" if win else ""))
    print(f"ascent:  target -> {result.target_path}, run dir -> "
          f"{result.ascent_run_dir or '(never flew)'}"
          + (f", optimizer_converged={result.optimization.get('optimizer_converged')}"
             if result.optimization else ""))
    inj = result.injection
    if inj is not None:
        err, tol, chk = inj["error"], inj["tolerance"], inj["checks"]
        verdict = lambda p: "PASS" if p else "FAIL"  # noqa: E731
        if err["delta_semi_major_axis_m"] is not None:
            print(f"injection: a   error {err['delta_semi_major_axis_m']:+12.1f} m   "
                  f"tolerance {tol['semi_major_axis_m']:10.1f} m   {verdict(chk['semi_major_axis'])}")
            print(f"           e   error {err['delta_eccentricity']:+12.2e}      "
                  f"tolerance {tol['eccentricity']:10.2e}      {verdict(chk['eccentricity'])}")
            print(f"           i   error {err['delta_inclination_deg']:+12.3f} deg  "
                  f"tolerance {tol['inclination_deg']:10.3f} deg  {verdict(chk['inclination'])}")
        else:
            print("injection: achieved insertion is not an orbit (hyperbolic state)")
        if err["delta_raan_deg"] is not None:
            print(f"           RAAN error {err['delta_raan_deg']:+11.3f} deg  "
                  f"tolerance {tol['raan_deg']:10.3f} deg  {verdict(chk['raan'])}")
        else:
            print("           RAAN not graded (target plane unconstrained)")
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    print(f"report:  {result.report_path}")
    if result.status != STATUS_OK:
        print(f"FAILED [{result.status}]: {result.message}")
        print(f"  reason codes: {', '.join(result.reason_codes)}")
        raise SystemExit(1)
    print(f"OK [{result.status}]: {result.message}")


def _cmd_rendezvous_studio(args):
    """E12-06/E12-08: replay the canonical sealed plan of a rendezvous mission
    as a Flight Lab run."""
    from orbitopt.rendezvous.config import load_rendezvous_config, load_reference_config
    from orbitopt.rendezvous.studio import build_studio_run, write_studio_run

    cfg = load_rendezvous_config(args.config) if args.config else load_reference_config()
    sealed = None
    if getattr(args, "sealed_plan", None):
        from orbitopt.rendezvous.canonical import read_sealed_plan
        sealed = read_sealed_plan(args.sealed_plan, cfg)
    elif getattr(args, "write_sealed_plan", None):
        from orbitopt.rendezvous.canonical import canonical_plan
        sealed = canonical_plan(cfg)
    studio = build_studio_run(cfg, sample_dt_s=args.dt, sealed=sealed,
                              refly_report=args.refly_report)
    if getattr(args, "write_sealed_plan", None):
        from orbitopt.rendezvous.canonical import write_sealed_plan
        write_sealed_plan(sealed, args.write_sealed_plan)
    root = write_studio_run(args.output, studio)
    ver = studio.sidecar["verification"]
    keepout = studio.sidecar["keepout"]
    if args.json:
        import json
        print(json.dumps({"run_dir": str(root), "run_id": studio.run.run_id,
                          "plan_digest": studio.sidecar["plan_digest"],
                          "passed": ver["passed"],
                          "physics_verified": studio.run.verification.physics_verified,
                          "safety_passed": (studio.sidecar["safety"] or {}).get("passed"),
                          "total_delta_v_m_s": ver["total_delta_v_m_s"],
                          "position_error_m": ver["position_error_m"],
                          "relative_speed_m_s": ver["relative_speed_m_s"],
                          "keepout_respected": keepout["respected"]}, indent=2))
        return
    verdict = "PASS" if ver["passed"] else "FAIL"
    physics = studio.run.verification.physics_verified
    physics_word = ("not assessed (no --refly-report matching this plan)"
                    if physics is None else str(physics))
    print(f"Rendezvous studio run: {root}")
    print(f"  plan digest  {studio.sidecar['plan_digest']}")
    print(f"  verdict      {verdict}  (Δv {ver['total_delta_v_m_s']:.3f} m/s, "
          f"pos err {ver['position_error_m']:.3e} m, rel speed {ver['relative_speed_m_s']:.3e} m/s, "
          f"keep-out {'clear' if keepout['respected'] else 'INTRUSION'}"
          f" @ {keepout['min_range_m']:.0f} m)")
    print(f"  physics      verified={physics_word}")
    print("  open in Flight Lab with `orbitopt view` or pass the dir to the UI")


def _cmd_gnc_studio(args):
    """E13-08: replay a sealed closed-loop GNC run as a Flight Lab run dir."""
    from orbitopt.gnc.studio import build_gnc_studio_run, write_gnc_studio_run

    assessment = None
    if args.leo_rdv_001:
        from orbitopt.gnc.studio import fly_leo_rdv_001_studio
        studio, outcome, assessment = fly_leo_rdv_001_studio(
            cluster=args.cluster, index=args.index,
            supervised=not args.no_supervise, verify=not args.no_verify)
        source = (f"LEO-RDV-001 sample {args.cluster}/{args.index} "
                  f"({'ok' if outcome.ok else f'FAILED ({outcome.failure_class})'})")
    else:
        studio = build_gnc_studio_run(args.run_log, verification_report=args.report)
        source = args.run_log
    root = write_gnc_studio_run(args.output, studio)
    sc = studio.sidecar
    indep = sc["independent_verification"] or {}
    classes = {cls: (line.get("result"), line.get("reason"))
               for cls, line in (indep.get("error_classes") or {}).items()}
    drops = sum(int(s["dropped"]) for s in (sc["measurement"] or {}).get("sensors", {}).values())
    if args.json:
        import json
        print(json.dumps({"run_dir": str(root), "run_id": studio.run.run_id,
                          "run_digest": sc["local_replay"]["run_digest"],
                          "source": source,
                          "independent_report": indep.get("report_digest"),
                          "error_classes": classes,
                          "frames_dropped": drops,
                          "supervisor_final_state": (sc.get("supervision") or {}).get("final_state")},
                         indent=2))
        return
    print(f"GNC studio run: {root}")
    print(f"  source       {source}")
    print(f"  run digest   {sc['local_replay']['run_digest']}")
    if indep:
        print(f"  report       {indep.get('report_digest')}")
        for cls, (result, reason) in classes.items():
            extra = f" ({reason})" if result == "not_checked" and reason else ""
            print(f"    {result.upper():<12} {cls}{extra}")
    else:
        print("  report       none consumed -- independent evidence line is EMPTY, "
              "not a pass")
    sup = (sc.get("supervision") or {}).get("final_state")
    print(f"  frames       {drops} dropped · supervisor final state {sup or 'n/a'}")
    print("  open in Flight Lab with `orbitopt view` or pass the dir to the UI")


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


# E14 LLM-assisted optimization. Each handler hands the argparse namespace to
# a pure function in orbitopt.optimization.commands or orbitopt.agent.commands,
# imported inside the handler so that `import orbitopt.cli` pulls in neither
# package. Exit codes: 0 accepted/verified/equal, 1 the
# command ran and the answer is no, 2 the request itself is wrong.
def _e14_call(function, *args, **kwargs):
    from orbitopt.optimization.commands import CommandError

    try:
        return function(*args, **kwargs)
    except CommandError as exc:
        import sys
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


def _print_statuses(report):
    if report is None:
        print("  no sealed result to grade")
        return
    claim = report.get("claim")
    print(f"  verdict      {report['verdict']}  (required: {', '.join(report['required']) or 'none'})")
    if claim:
        print(f"  claim        {claim['label']} — {claim['meaning']}")
    for name, status in report["statuses"].items():
        print(f"  {name:<24} {status['outcome']:<13} {status['reason']}")
    for finding in report["findings"]:
        print(f"  finding      [{finding['code']}] {finding['path'] or '/'}: {finding['message']}"
              + ("  (fatal)" if finding["fatal"] else ""))


def _cmd_optimization(args):
    """`orbitopt optimization validate|verify`: the E14 IR and the verification guard, no LLM."""
    if args.optimization_command == "validate":
        from orbitopt.optimization.commands import validate_file
        summary = _e14_call(validate_file, args.problem)
        if args.json:
            print(json.dumps(summary, indent=2))
        elif summary["valid"]:
            s = summary["structure"]
            print(f"VALID {summary['id']} (IR {summary['schemaVersion']})")
            print(f"  digest       {summary['digest']}")
            print(f"  structure    {s['class']} ({s['form']}): {s['variables']} variable(s), {s['objectives']} "
                  f"objective(s), {s['constraints']} constraint(s)")
            print(f"  solvers      {', '.join(summary['compatible_solvers']) or 'none installed'}")
            for solver_id, why in summary["unavailable_solvers"].items():
                print(f"  unavailable  {solver_id}: {why}")
        else:
            print(f"INVALID {args.problem}")
            for e in summary["errors"]:
                print(f"  {e['path'] or '/'}: [{e['code']}] {e['message']}")
        raise SystemExit(0 if summary["valid"] else 1)
    from orbitopt.agent.commands import verify_run_dir
    summary = _e14_call(verify_run_dir, args.run_dir, expected_manifest_digest=args.expect_digest)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        claim = summary.get("verification_claim")
        print(f"{claim['label'] if claim else 'NOT VERIFIED'} {summary['run_dir']} ({summary['kind']} run"
              + (f", recorded status {summary['recorded_status']}" if summary["recorded_status"] else "") + ")")
        for problem in summary["integrity"]:
            print(f"  integrity    {problem}")
        _print_statuses(summary["report"])
    raise SystemExit(0 if summary["verified"] else 1)


def _agent_provider(args):
    if args.provider is None:
        return None
    from orbitopt.agent.commands import build_provider
    return _e14_call(build_provider, args.provider, model=args.model, base_url=args.base_url,
                     api_key_env=args.api_key_env, mock_replies=args.mock_replies, cassette=args.cassette)


def _adaptive_config(args):
    """The E14C-03 trigger config for ``agent solve --planner adaptive``, ``None`` for every other planner."""
    if args.planner != "adaptive":
        return None
    from orbitopt.agent.runtime import AdaptiveConfig
    return _e14_call(AdaptiveConfig.from_dict,
                     {k: v for k, v in (("triggers", _name_list(args.llm_triggers)),
                                        ("fast_path", _name_list(args.fast_path)),
                                        ("max_escalations", args.max_llm_consults),
                                        ("ambiguity", args.modeling_ambiguity),
                                        ("on_provider_failure", args.llm_failure)) if v is not None})


def _name_list(text):
    return None if text is None else [t.strip() for t in text.split(",") if t.strip()]


def _cmd_agent(args):
    """`orbitopt agent compile|solve|replay`: the E14 compiler and agent runtime."""
    from orbitopt.agent import commands
    from orbitopt.agent.runtime import BudgetEvent

    if args.agent_command == "compile":
        summary = _e14_call(commands.compile_prompt, args.prompt_file, args.output, _agent_provider(args),
                            report=args.report, allow_draft=args.allow_draft)
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"{summary['outcome'].upper()} after {summary['attempts']} round(s), "
                  f"{summary['usage']['total']} tokens")
            if summary["problem_path"]:
                print(f"  problem      {summary['problem_path']}  ({summary['problem_digest']})")
            for a in summary["assumptions"]:
                print(f"  assumption   {a['about']}: {a['text']}")
            for key, label in (("missing_parameters", "missing"), ("ambiguities", "ambiguous"),
                               ("questions", "question")):
                for q in summary[key]:
                    print(f"  {label:<12} {q['text']}" + (f" ({q['about']})" if q["about"] else ""))
            if summary["unsupported"]:
                print(f"  unsupported  {summary['unsupported']['category']}: {summary['unsupported']['explanation']}")
            for v in summary["violations"]:
                print(f"  violation    {v['kind']} {v['item']}: {v['message']}")
            for e in summary["errors"]:
                print(f"  error        {e['path'] or '/'}: [{e['code']}] {e['message']}")
            if summary["draft_path"]:
                print(f"  draft        {summary['draft_path']} (not an IR problem)")
            elif not summary["accepted"]:
                print("  no problem written" + ("; the model returned no draft" if args.allow_draft
                                                else " (--allow-draft writes the model's draft)"))
            print(f"  report       {summary['report_path']}")
        raise SystemExit(0 if summary["accepted"] else 1)
    if args.agent_command == "solve":
        from orbitopt.optimization import Budget
        budget = Budget(max_evaluations=args.max_evaluations, max_iterations=args.max_iterations,
                        max_wall_s=args.max_seconds, max_tokens=args.max_tokens)
        summary = _e14_call(commands.solve_file, args.problem, args.output, budget=budget, seed=args.seed,
                            planner=args.planner, provider=_agent_provider(args), adaptive=_adaptive_config(args))
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            claim = summary.get("verification_claim")
            head = claim["label"] if claim else summary["status"].upper()
            print(f"{head} ({summary['stop_reason']}) after {summary['iterations']} "
                  f"iteration(s), {summary['usage']['evaluations']} evaluations, {summary['usage']['tokens']} tokens")
            for consult in summary["llm_triggers"]:
                print(f"  llm consult  {consult['trigger']}: {consult['detail']}")
            for failure in summary["llm_provider_errors"]:
                answered = ("answered by the rule plan" if failure["fallback"] == "rule_plan"
                            else "the step was refused")
                print(f"  llm failed   {failure['kind']} from {failure['provider']} ({failure['exception']}); "
                      f"{answered}")
            if summary["solver_id"]:
                print(f"  best         {summary['solver_id']}: {summary['objective_values']} at {summary['x']}")
            for name, outcome in summary["statuses"].items():
                print(f"  {name:<24} {outcome}")
            for event in summary["budget"]:
                print(f"  budget       {BudgetEvent.from_dict(event).describe()}")
            print(f"  run          {summary['run_dir']}")
            print(f"  manifest     {summary['manifest_digest']}  (keep it; pass it to replay --expect-digest)")
        raise SystemExit(0 if summary["verified"] else 1)
    summary = _e14_call(commands.replay_dir, args.run_dir, expected_manifest_digest=args.expect_digest)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"{summary['status'].upper()} {summary['run_dir']} (sealed verdict: {summary['sealed_verdict']})")
        print(f"  trace        recorded {summary['recorded_digest']}, replayed {summary['replayed_digest']}")
        for problem in summary["integrity"]:
            print(f"  integrity    {problem}")
        for difference in summary["differences"]:
            print(f"  differs      {difference}")
    raise SystemExit(0 if summary["equal"] else 1)


def build_parser() -> argparse.ArgumentParser:
    mission_ids = ", ".join(m.id for m in list_missions())

    parser = argparse.ArgumentParser(
        prog="orbitopt",
        description="orbitopt -- orbital trajectory optimization + Mission Control 3D viewer",
    )
    parser.add_argument("--env-file", default=None, metavar="FILE",
                        help="read KEY=VALUE lines (e.g. the LLM_* provider variables) into the environment "
                             "first; variables already set win and no value is printed")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("app", help="launch the Mission Control desktop app (default)")

    view = sub.add_parser("view", help="open the single-scene 3D viewer")
    view.add_argument("scene", nargs="?", default="solar-system",
                      help=f"a mission id ({mission_ids}), path/to/mission.yaml or path/to/scene.json")

    export = sub.add_parser("export", help="write a mission's SceneData JSON to a file")
    export.add_argument("scene", help=f"a mission id ({mission_ids})")
    export.add_argument("-o", "--output", help="output path (default: <scene>.json)")

    sub.add_parser("missions", help="list every registered mission id (built-in + plugins)")

    bench = sub.add_parser("benchmarks",
                           help="physics benchmark scenarios against public reference data / "
                                "analytic solutions (expected values + tolerances; exit 1 on fail)")
    bench.add_argument("--json", action="store_true", help="print the results as JSON")
    bench.add_argument("keys", nargs="*", metavar="KEY",
                       help="benchmark keys to run (default: all of kepler_two_body, "
                            "j2_secular_drift, starship_booster_catch)")

    validate = sub.add_parser("validate", help="schema-check a mission config file (no compute)")
    validate.add_argument("config", help="path to a mission config YAML/JSON file")

    run = sub.add_parser("run", help="validate, run, and export a mission config to a scene file")
    run.add_argument("config", help="path to a mission config YAML/JSON file")
    run.add_argument("-o", "--out", help="output scene path (default: the config's output.scene_file)")
    run.add_argument("--skip-verify", action="store_true",
                     help="skip the high-fidelity result verification (faster, less trustworthy)")

    lw = sub.add_parser("launch-window",
                        help="daily launch windows from a launch site into an orbit plane / asymptote")
    lw.add_argument("site", help="launch site id, name or alias (see orbitopt/data/launch_sites.yaml)")
    lw.add_argument("--inclination", type=float, help="target orbit inclination [deg]")
    lw.add_argument("--raan", type=float, default=0.0, help="target RAAN at --epoch [deg] (default 0)")
    lw.add_argument("--epoch", default="2000-01-01T00:00:00Z",
                    help="UTC epoch of --raan / --ltan, ISO-8601 or MJD2000")
    lw.add_argument("--altitude-km", type=float,
                    help="circular altitude; makes RAAN regress at the J2 rate")
    lw.add_argument("--ltan", type=float,
                    help="sun-synchronous plane: local time of ascending node [h] (overrides --raan)")
    lw.add_argument("--rla", type=float, help="departure asymptote right ascension [deg]")
    lw.add_argument("--dla", type=float, help="departure asymptote declination [deg]")
    lw.add_argument("--start", help="start of the search, UTC (default: --epoch)")
    lw.add_argument("--days", type=float, default=1.0, help="search span [days] (default 1)")
    lw.add_argument("--dogleg", type=float, default=0.0,
                    help="plane-change budget [deg]; 0 = instantaneous in-plane windows")
    lw.add_argument("--azimuth", type=float, nargs=2, action="append", metavar=("START", "END"),
                    help="allowed azimuth corridor, clockwise [deg]; repeatable "
                         "(default: the site's range-safety corridors)")
    lw.add_argument("--ignore-corridors", action="store_true",
                    help="plane windows: do not filter by the site's azimuth corridors")
    lw.add_argument("--step", type=float, default=60.0, help="scan step [s] (default 60)")
    lw.add_argument("--json", action="store_true", help="print JSON instead of a table")

    launch = sub.add_parser(
        "launch",
        help="M-04: launch window -> ascent optimization -> injection verification in "
             "one command (site + rocket + target orbit in, VerificationReport out)")
    launch.add_argument("--site", required=True,
                        help="launch site id/name/alias (see `orbitopt launch-window`)")
    launch.add_argument("--vehicle", required=True, metavar="NAME|PATH",
                        help="rocket: packaged vehicle name (data/flightlab/vehicles) "
                             "or a vehicle YAML path")
    launch.add_argument("--orbit", required=True, metavar="PxAPO@INC",
                        help="target orbit as PERIxAPO@INC (km altitudes, deg), "
                             "e.g. 400x400@51.6")
    launch.add_argument("--date", required=True,
                        help="not-before launch epoch (ISO-8601; date-only = 00:00Z)")
    launch.add_argument("--raan", type=float, default=None, metavar="DEG",
                        help="target RAAN at --date [deg]; constrains the launch plane, "
                             "the in-plane node pass becomes the liftoff epoch")
    launch.add_argument("--window-days", type=float, default=14.0, metavar="D",
                        help="RAAN-constrained: in-plane epoch search horizon "
                             "[days] from --date (default 14)")
    launch.add_argument("-o", "--output", required=True, metavar="DIR",
                        help="output directory (target.yaml, ascent/ run, "
                             "launch.verification.json)")
    launch.add_argument("--objective", choices=("payload", "reserve", "booster_reserve"),
                        default="payload", help="objective to maximize (default payload)")
    launch.add_argument("--payload-kg", type=float, default=0.0, metavar="KG",
                        help="fixed payload for the reserve objectives (default 0)")
    launch.add_argument("--seed", type=int, default=42,
                        help="RNG seed -- fixed seed gives reproducible runs (default 42)")
    launch.add_argument("--algorithm", choices=("cmaes", "pso_gen", "sade"), default="cmaes",
                        help="global search algorithm (default cmaes; sade is serial)")
    launch.add_argument("--generations", type=int, default=60, metavar="G",
                        help="global search generations (default 60)")
    launch.add_argument("--population", type=int, default=48, metavar="N",
                        help="population / swarm size (default 48)")
    launch.add_argument("--workers", type=int, default=0, metavar="N",
                        help="parallel fitness processes (default: up to 8 cores)")
    launch.add_argument("--no-local", action="store_true",
                        help="skip the SLSQP local refinement")
    launch.add_argument("--no-refly", action="store_true",
                        help="skip the tudatpy insertion re-fly of the winner")
    launch.add_argument("--timeout", type=float, default=300.0, metavar="S",
                        help="OpenTsiolkovsky subprocess timeout [s] (default 300)")
    launch.add_argument("--json", action="store_true",
                        help="also print the pipeline result as JSON")

    rendezvous = sub.add_parser(
        "rendezvous", help="E12-06 orbital rendezvous tools (Mission Studio replay runs)")
    rendezvous_sub = rendezvous.add_subparsers(dest="rendezvous_command", required=True)
    rendezvous_studio = rendezvous_sub.add_parser(
        "studio",
        help="replay a rendezvous mission as a Flight Lab run dir: target/chaser tracks, "
             "relative-state telemetry, maneuver timeline and the graded verification "
             "(config in, Mission-Studio replay out; opens with `orbitopt view`)")
    rendezvous_studio.add_argument("--config", default=None, metavar="PATH",
                                   help="rendezvous mission config YAML (default: packaged "
                                        "LEO-RDV-001 reference)")
    rendezvous_studio.add_argument("-o", "--output", required=True, metavar="DIR",
                                   help="output run dir (manifest.json + trajectories/ + "
                                        "mission.json/replay.json/rendezvous.json)")
    rendezvous_studio.add_argument("--dt", type=float, default=5.0, metavar="S",
                                   help="track sample interval [s] (default 5)")
    rendezvous_studio.add_argument("--sealed-plan", default=None, metavar="PATH",
                                   help="sealed canonical plan document to replay "
                                        "(E12-08; digest-verified against the config; "
                                        "default: seal the config here)")
    rendezvous_studio.add_argument("--write-sealed-plan", default=None, metavar="PATH",
                                   help="also write the consumed sealed plan document here")
    rendezvous_studio.add_argument("--refly-report", default=None, metavar="PATH",
                                   help="rendezvous-refly report JSON (from "
                                        "`python -m orbitopt.verify.rendezvous_refly`): the "
                                        "independent re-flight evidence that sets "
                                        "physics_verified (same plan digest required)")
    rendezvous_studio.add_argument("--json", action="store_true", help="print the verdict as JSON")

    gnc = sub.add_parser(
        "gnc", help="E13-08 closed-loop GNC tools (Mission Studio replay runs)")
    gnc_sub = gnc.add_subparsers(dest="gnc_command", required=True)
    gnc_studio = gnc_sub.add_parser(
        "studio",
        help="replay a sealed GNC closed-loop run as a Flight Lab run dir: truth/estimate "
             "tracks, covariance ellipsoids, measurement/control/supervision events and the "
             "two evidence lines (local replay vs E13-07 report); opens with `orbitopt view`")
    gnc_studio_mode = gnc_studio.add_mutually_exclusive_group(required=True)
    gnc_studio_mode.add_argument("--run-log", default=None, metavar="PATH",
                                 help="sealed gnc-run-log-1.0 JSON to replay")
    gnc_studio_mode.add_argument("--leo-rdv-001", action="store_true",
                                 help="fly the reference LEO-RDV-001 closed-loop sample "
                                      "(supervised) and replay it, verified")
    gnc_studio.add_argument("--report", default=None, metavar="PATH",
                            help="verification-report-1.0 JSON (kind gnc-closed-loop) to "
                                 "consume as the independent evidence line; bound-checked "
                                 "against the log")
    gnc_studio.add_argument("--cluster", type=int, default=1, metavar="N",
                            help="--leo-rdv-001: campaign cluster (default 1)")
    gnc_studio.add_argument("--index", type=int, default=5, metavar="N",
                            help="--leo-rdv-001: cluster index (default 5)")
    gnc_studio.add_argument("--no-supervise", action="store_true",
                            help="--leo-rdv-001: fly without the safety supervisor")
    gnc_studio.add_argument("--no-verify", action="store_true",
                            help="--leo-rdv-001: skip the E13-07 report (honest gap: the "
                                 "studio then shows no independent evidence line)")
    gnc_studio.add_argument("-o", "--output", required=True, metavar="DIR",
                            help="output run dir (manifest.json + trajectories/ + gnc.json)")
    gnc_studio.add_argument("--json", action="store_true", help="print the summary as JSON")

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

    # E5-03 (task #270): cross-environment mission orchestration. The parser
    # is declared here (not delegated) so scripts/generate_api_reference.py
    # can extract it from this file's AST; execution lives in
    # orbitopt.crossenv.
    crossenv = sub.add_parser(
        "crossenv",
        help="E5-03 cross-environment mission orchestration (versioned FlightRun / "
             "HandoffState exchange between the tudatpy and gfold environments)")
    crossenv_sub = crossenv.add_subparsers(dest="crossenv_command", required=True)
    crossenv_run = crossenv_sub.add_parser(
        "run", help="run the whole plan: each stage in its declared Python environment")
    crossenv_run.add_argument("--plan", required=True, metavar="FILE",
                              help="crossenv plan YAML (orbitopt.crossenv.plan v1)")
    crossenv_run.add_argument("-o", "--out", metavar="DIR",
                              help="output root (default: the plan's `out` key)")
    crossenv_run.add_argument("--env", action="append", default=[], metavar="NAME=PYTHON",
                              help="override/add an environment interpreter (repeatable)")
    crossenv_run.add_argument("--json", action="store_true",
                              help="print the mission report as JSON")
    crossenv_run.add_argument("--quiet", action="store_true", help="no progress output")
    crossenv_run.add_argument("--resume", action="store_true", default=True,
                              help="reuse stages whose sealed exchange still verifies (default)")
    crossenv_run.add_argument("--no-resume", action="store_false", dest="resume",
                              help="re-run every stage even if a sealed exchange verifies")
    crossenv_verify = crossenv_sub.add_parser(
        "verify", help="re-validate one sealed exchange (schema + all digests)")
    crossenv_verify.add_argument("exchange_dir", metavar="EXCHANGE_DIR")
    crossenv_verify.add_argument("--json", action="store_true")
    crossenv_stage = crossenv_sub.add_parser(
        "stage", help="internal: run one plan stage in the interpreter this process uses")
    crossenv_stage.add_argument("--plan", required=True)
    crossenv_stage.add_argument("--stage", required=True)
    crossenv_stage.add_argument("--out", required=True)

    # E14 LLM-assisted optimization. Declared here so
    # scripts/generate_api_reference.py extracts them; execution lives in
    # orbitopt.optimization.commands and orbitopt.agent.commands. The
    # provider options are repeated per command because the reference
    # generator reads only direct add_argument calls.
    optimization = sub.add_parser(
        "optimization", help="E14 optimization IR tools: validate a problem, re-grade a saved run (no LLM)")
    optimization_sub = optimization.add_subparsers(dest="optimization_command", required=True)
    opt_validate = optimization_sub.add_parser(
        "validate", help="validate an IR problem JSON: errors, or its digest, structure class and compatible solvers")
    opt_validate.add_argument("problem", metavar="PROBLEM_JSON")
    opt_validate.add_argument("--json", action="store_true", help="print the summary as JSON")
    opt_verify = optimization_sub.add_parser(
        "verify", help="re-grade a saved run (agent run dir or sealed run) with the verification guard; "
                       "exit 0 only when it is verified")
    opt_verify.add_argument("run_dir", metavar="RUN_DIR")
    opt_verify.add_argument("--expect-digest", default=None, metavar="SHA256",
                            help="the manifest digest `agent solve` printed; a different manifest fails")
    opt_verify.add_argument("--json", action="store_true", help="print the summary as JSON")

    agent = sub.add_parser("agent", help="E14 LLM-assisted optimization: compile a statement, solve, replay")
    agent_sub = agent.add_subparsers(dest="agent_command", required=True)
    agent_compile = agent_sub.add_parser(
        "compile", help="compile a natural-language statement into an IR problem plus a compile report")
    agent_compile.add_argument("--prompt-file", required=True, metavar="FILE", help="the problem statement")
    agent_compile.add_argument("-o", "--output", required=True, metavar="PROBLEM_JSON",
                               help="where the problem goes; written only when the compile is accepted")
    agent_compile.add_argument("--report", default=None, metavar="FILE",
                               help="compile report JSON (default: <output stem>.compile.json)")
    agent_compile.add_argument("--allow-draft", action="store_true",
                               help="on a refused compile, write the model's raw draft (not IR) to --output")
    agent_compile.add_argument("--provider", required=True, choices=["mock", "env", "openai-compatible", "local", "replay"],
                               help="LLM provider; env: the one the LLM_* variables configure")
    agent_compile.add_argument("--model", default=None, help="model name (openai-compatible, local)")
    agent_compile.add_argument("--base-url", default=None, metavar="URL",
                               help="API base URL (openai-compatible; local defaults to Ollama)")
    agent_compile.add_argument("--api-key-env", default=None, metavar="NAME",
                               help="environment variable holding the API key (default LLM_API_KEY); "
                                    "the key itself is never a command-line argument")
    agent_compile.add_argument("--mock-replies", default=None, metavar="FILE",
                               help="mock provider: JSON list of replies, strings or objects")
    agent_compile.add_argument("--cassette", default=None, metavar="FILE",
                               help="record every model call to this cassette (served back with --provider replay)")
    agent_compile.add_argument("--json", action="store_true", help="print the compile report as JSON")
    agent_solve = agent_sub.add_parser(
        "solve", help="run the bounded agent loop on an IR problem and save a replayable run dir; "
                      "exit 0 only when the answer is verified")
    agent_solve.add_argument("problem", metavar="PROBLEM_JSON")
    agent_solve.add_argument("-o", "--output", required=True, metavar="RUN_DIR", help="new run directory")
    agent_solve.add_argument("--max-iterations", type=int, required=True, metavar="N",
                             help="planner proposals, accepted or refused")
    agent_solve.add_argument("--max-evaluations", type=int, required=True, metavar="N",
                             help="problem evaluations: solvers, the guard and alternate solvers")
    agent_solve.add_argument("--max-seconds", type=float, default=None, metavar="S",
                             help="wall clock (default: the problem's, else 600)")
    agent_solve.add_argument("--max-tokens", type=int, default=None, metavar="T",
                             help="LLM tokens (default: the problem's, else 200000)")
    agent_solve.add_argument("--planner", default="rule", choices=["rule", "llm", "adaptive"],
                             help="rule (deterministic, no LLM), llm (needs --provider) or adaptive (the rules by "
                                  "default, the model only on a trigger; needs --provider)")
    agent_solve.add_argument("--llm-triggers", default=None, metavar="NAMES",
                             help="--planner adaptive: which triggers may consult the model, comma separated "
                                  "(modeling_ambiguity, structure_unrecognised, solver_stall, "
                                  "scientific_hypothesis); default: all four")
    agent_solve.add_argument("--fast-path", default=None, metavar="CLASSES",
                             help="--planner adaptive: classes that never raise structure_unrecognised, comma "
                                  "separated (lp, convex_qp, milp, nlp by default)")
    agent_solve.add_argument("--max-llm-consults", type=int, default=None, metavar="N",
                             help="--planner adaptive: most model calls one run may make (default 3)")
    agent_solve.add_argument("--modeling-ambiguity", default=None, metavar="TEXT",
                             help="--planner adaptive: the reading the compile left open, which triggers one "
                                  "modeling_ambiguity consult")
    agent_solve.add_argument("--llm-failure", choices=("fallback", "strict"), default=None,
                             help="--planner adaptive: what a failed provider call does: fall back to the rule "
                                  "plan (default) or refuse the step (strict)")
    agent_solve.add_argument("--seed", type=int, default=0, metavar="K", help="run seed (default 0)")
    agent_solve.add_argument("--provider", default=None, choices=["mock", "env", "openai-compatible", "local", "replay"],
                             help="LLM provider for --planner llm and --planner adaptive; env: the one the LLM_* "
                                  "variables configure")
    agent_solve.add_argument("--model", default=None, help="model name (openai-compatible, local)")
    agent_solve.add_argument("--base-url", default=None, metavar="URL",
                             help="API base URL (openai-compatible; local defaults to Ollama)")
    agent_solve.add_argument("--api-key-env", default=None, metavar="NAME",
                             help="environment variable holding the API key (default LLM_API_KEY); "
                                  "the key itself is never a command-line argument")
    agent_solve.add_argument("--mock-replies", default=None, metavar="FILE",
                             help="mock provider: JSON list of replies, strings or objects")
    agent_solve.add_argument("--cassette", default=None, metavar="FILE",
                             help="record every model call to this cassette (served back with --provider replay)")
    agent_solve.add_argument("--json", action="store_true", help="print the run summary as JSON")
    agent_replay = agent_sub.add_parser(
        "replay", help="re-execute a saved run from its recorded proposals, no LLM call; "
                       "exit 0 only when nothing diverged")
    agent_replay.add_argument("run_dir", metavar="RUN_DIR")
    agent_replay.add_argument("--expect-digest", default=None, metavar="SHA256",
                              help="the manifest digest `agent solve` printed; a different manifest diverges")
    agent_replay.add_argument("--json", action="store_true", help="print the replay report as JSON")
    plan = sub.add_parser("plan", help="E18 mission-plan review: draft a plan from natural language")
    plan_sub = plan.add_subparsers(dest="plan_command", required=True)
    plan_draft = plan_sub.add_parser(
        "draft", help="draft a mission plan from a natural-language statement, with a review report; "
                      "exit 0 only when the draft validates")
    plan_draft.add_argument("--prompt-file", required=True, metavar="FILE", help="the plan statement")
    plan_draft.add_argument("-o", "--output", required=True, metavar="PLAN_JSON",
                            help="where the plan goes; written only when the draft validates")
    plan_draft.add_argument("--report", default=None, metavar="FILE",
                            help="review report JSON (default: <output stem>.draft.json)")
    plan_draft.add_argument("--provider", required=True, choices=["mock", "env", "openai-compatible", "local", "replay"],
                            help="LLM provider; env: the one the LLM_* variables configure")
    plan_draft.add_argument("--model", default=None, help="model name (openai-compatible, local)")
    plan_draft.add_argument("--base-url", default=None, metavar="URL", help="API base URL")
    plan_draft.add_argument("--api-key-env", default=None, metavar="NAME",
                            help="environment variable holding the API key (default LLM_API_KEY)")
    plan_draft.add_argument("--mock-replies", default=None, metavar="FILE",
                            help="mock provider: JSON list of replies, strings or objects")
    plan_draft.add_argument("--cassette", default=None, metavar="FILE",
                            help="record every model call to this cassette (served back with --provider replay)")
    plan_draft.add_argument("--json", action="store_true", help="print the review report as JSON")
    plan_replan = plan_sub.add_parser(
        "replan", help="redraft an existing plan from a natural-language statement (E29-02), preserving "
                       "its locked constraints and budgets; exit 0 only when no approval is needed")
    plan_replan.add_argument("--base", required=True, metavar="BASE_PLAN_JSON", help="the plan to replan")
    plan_replan.add_argument("--prompt-file", required=True, metavar="FILE", help="the replan statement")
    plan_replan.add_argument("-o", "--output", required=True, metavar="PLAN_JSON",
                             help="where the replanned plan goes; written only when no approval is needed")
    plan_replan.add_argument("--report", default=None, metavar="FILE",
                             help="replan report JSON (default: <output stem>.replan.json)")
    plan_replan.add_argument("--provider", required=True, choices=["mock", "env", "openai-compatible", "local", "replay"],
                             help="LLM provider; env: the one the LLM_* variables configure")
    plan_replan.add_argument("--model", default=None, help="model name (openai-compatible, local)")
    plan_replan.add_argument("--base-url", default=None, metavar="URL", help="API base URL")
    plan_replan.add_argument("--api-key-env", default=None, metavar="NAME",
                             help="environment variable holding the API key (default LLM_API_KEY)")
    plan_replan.add_argument("--mock-replies", default=None, metavar="FILE",
                             help="mock provider: JSON list of replies, strings or objects")
    plan_replan.add_argument("--cassette", default=None, metavar="FILE",
                             help="record every model call to this cassette (served back with --provider replay)")
    plan_replan.add_argument("--json", action="store_true", help="print the replan report as JSON")
    transfer = sub.add_parser(
        "transfer", help="E19 no-code Earth-Mars workflow: form -> plan, review, approval, "
                         "screening run and offline replay (no provider, no ephemeris)")
    transfer_sub = transfer.add_subparsers(dest="transfer_command", required=True)
    tr_build = transfer_sub.add_parser(
        "build", help="build a transfer request and workflow plan from a no-code form JSON; "
                      "writes plan and request, exit 0 only when both validate")
    tr_build.add_argument("--form", required=True, metavar="FILE", help="no-code form JSON")
    tr_build.add_argument("--plan", required=True, metavar="FILE", help="where the plan goes")
    tr_build.add_argument("--request", required=True, metavar="FILE", help="where the request goes")
    tr_build.add_argument("--json", action="store_true", help="print the review report as JSON")
    tr_review = transfer_sub.add_parser(
        "review", help="print the E18 review of a workflow plan (validity, applicability, budgets)")
    tr_review.add_argument("--plan", required=True, metavar="FILE")
    tr_review.add_argument("--json", action="store_true", help="print the review report as JSON")
    tr_approve = transfer_sub.add_parser(
        "approve", help="approve a workflow plan, binding the approval to its resolved digest")
    tr_approve.add_argument("--plan", required=True, metavar="FILE")
    tr_approve.add_argument("-o", "--output", required=True, metavar="FILE",
                            help="where the approved plan goes")
    tr_approve.add_argument("--approver", required=True)
    tr_approve.add_argument("--approved-at", required=True, metavar="ISO8601")
    tr_approve.add_argument("--expected-digest", default=None, metavar="SHA256",
                            help="refuse when the plan no longer resolves to this digest")
    tr_run = transfer_sub.add_parser(
        "run", help="run an approved workflow plan over a candidates JSON file and seal a bundle; "
                    "no high-fidelity propagator is available from the CLI, so promotion is "
                    "screen-only unless --require-high-fidelity (which then refuses as unavailable data)")
    tr_run.add_argument("--plan", required=True, metavar="FILE")
    tr_run.add_argument("--request", required=True, metavar="FILE")
    tr_run.add_argument("--candidates", default=None, metavar="FILE",
                        help="JSON array of transfer_candidate documents")
    tr_run.add_argument("-o", "--output", required=True, metavar="FILE", help="bundle JSON to write")
    tr_run.add_argument("--require-high-fidelity", action="store_true",
                        help="require a propagator (unavailable from the CLI: refuses)")
    tr_run.add_argument("--json", action="store_true", help="print the workflow report as JSON")
    tr_replay = transfer_sub.add_parser(
        "replay", help="replay a sealed bundle offline; exit 0 only when every check passes")
    tr_replay.add_argument("--bundle", required=True, metavar="FILE")
    tr_replay.add_argument("-o", "--output", default=None, metavar="FILE",
                           help="write the replay result JSON here")
    tr_replay.add_argument("--json", action="store_true", help="print the replay result as JSON")
    tr_compare = transfer_sub.add_parser(
        "compare", help="compare two sealed workflow bundles side by side")
    tr_compare.add_argument("--a", required=True, metavar="FILE")
    tr_compare.add_argument("--b", required=True, metavar="FILE")
    tr_compare.add_argument("--json", action="store_true", help="print the comparison as JSON")
    env = sub.add_parser("env", help="E20 space environment: registry model selection and replays")
    env_sub = env.add_subparsers(dest="env_command", required=True)
    env_select = env_sub.add_parser(
        "select", help="print the selection report: applicability, provenance, measured cost "
                       "and validity limits of every registered model")
    env_select.add_argument("--frame", default="GCRS", metavar="FRAME")
    env_select.add_argument("--altitude-km", type=float, default=400.0, metavar="KM",
                            dest="altitude_km", help="circular altitude the validity domain is probed at")
    env_select.add_argument("--epoch-mjd2000", type=float, default=0.0, metavar="MJD",
                            dest="epoch_mjd2000")
    env_select.add_argument("--stack", default=None, metavar="FILE",
                            help="replay a saved force-stack-1.0 document and disclose only its enabled models")
    env_select.add_argument("--foundation", action="store_true",
                            help="add the reference third-body models from the tudat/SPICE backend")
    env_select.add_argument("--indent", type=int, default=None, metavar="N")
    env_replay = env_sub.add_parser(
        "replay", help="replay a sealed environment comparison; the report includes the "
                       "selection disclosure of the sealed plan's models")
    env_replay.add_argument("directory", metavar="DIR")

    cislunar = sub.add_parser(
        "cislunar", help="E18 deterministic cislunar execution: candidate generation, "
                         "propagation, model comparison and sensitivity sweep")
    cislunar_sub = cislunar.add_subparsers(dest="cislunar_command", required=True)
    cis_run = cislunar_sub.add_parser(
        "run", help="run the frozen E18-01 case through the E18-02 plan (default plan "
                    "unless --plan is given) and write execution.json; exit 0 only when every check passes")
    cis_run.add_argument("-o", "--output", required=True, metavar="DIR",
                         help="output directory for execution.json")
    cis_run.add_argument("--plan", default=None, metavar="FILE",
                         help="mission-plan JSON (default: the built-in five-stage plan)")
    cis_run.add_argument("--seed", type=int, default=0, help="solver and sweep seed (default 0)")
    cis_run.add_argument("--sweep-n", type=int, default=8, metavar="N",
                         help="sensitivity-sweep points (default 8)")
    cis_run.add_argument("--sweep-sampler", default="lhs", metavar="NAME",
                         help="E15 space-filling sampler (default lhs)")
    cis_run.add_argument("--json", action="store_true",
                         help="print the full execution report as JSON")
    cis_verify = cislunar_sub.add_parser(
        "verify", help="independently verify a written execution.json against the frozen "
                       "reference case (E18-05); exit 0 only when the verdict is passed")
    cis_verify.add_argument("-o", "--output", required=True, metavar="DIR",
                            help="output directory for verification.json")
    cis_verify.add_argument("--execution", required=True, metavar="FILE|DIR",
                            help="execution.json file, or a directory holding one")
    cis_verify.add_argument("--json", action="store_true",
                            help="print the full verification report as JSON")
    cis_compare = cislunar_sub.add_parser(
        "compare", help="compare the nominal and risk-aware candidates on the frozen case "
                        "(E18-06); exit 0 only when both arms are qualified")
    cis_compare.add_argument("-o", "--output", required=True, metavar="DIR",
                             help="output directory for comparison.json")
    cis_compare.add_argument("--seed", type=int, default=0,
                             help="scenario-design seed (default 0)")
    cis_compare.add_argument("--scenario-n", type=int, default=16, metavar="N",
                             help="bounded scenario count for risk-aware scoring (default 16)")
    cis_compare.add_argument("--sampler", default="lhs", metavar="NAME",
                             help="E15 space-filling sampler (default lhs)")
    cis_compare.add_argument("--json", action="store_true",
                             help="print the full comparison report as JSON")
    execution = sub.add_parser(
        "execution", help="E31 capacity/demand measurement and remote qualification (no compute stack)")
    execution_sub = execution.add_subparsers(dest="execution_command", required=True)
    exec_assess = execution_sub.add_parser(
        "assess", help="measure local capacity and assess remote demand; exit 0 (measurement succeeded)")
    exec_assess.add_argument("--jobs", type=int, default=4, help="timed local runs (default 4)")
    exec_assess.add_argument("--arrival-rate", type=float, default=0.0, metavar="JOBS/S",
                             help="offered arrival rate in jobs/s (default 0: demand unmeasured)")
    exec_assess.add_argument("--workers", type=int, default=None,
                             help="local worker pool size (default: os.cpu_count())")
    exec_assess.add_argument("--queue-wait", type=float, action="append", default=[],
                             metavar="SECONDS",
                             help="observed queue-wait sample in seconds (repeatable)")
    exec_assess.add_argument("-o", "--output", default=None, metavar="FILE",
                             help="write the assessment JSON here")
    exec_assess.add_argument("--json", action="store_true", help="print the assessment as JSON")
    exec_qualify = execution_sub.add_parser(
        "qualify", help="qualify remote parity/retries/cancellation only if demand is justified; "
                        "exit 0 only when qualified")
    exec_qualify.add_argument("--jobs", type=int, default=4, help="timed local runs (default 4)")
    exec_qualify.add_argument("--arrival-rate", type=float, default=0.0, metavar="JOBS/S",
                              help="offered arrival rate in jobs/s (default 0: not justified)")
    exec_qualify.add_argument("--workers", type=int, default=None,
                              help="local worker pool size (default: os.cpu_count())")
    exec_qualify.add_argument("--queue-wait", type=float, action="append", default=[],
                              metavar="SECONDS",
                              help="observed queue-wait sample in seconds (repeatable)")
    exec_qualify.add_argument("--worker-root", default=None, metavar="DIR",
                              help="remote worker work directory (default: a temp directory)")
    exec_qualify.add_argument("-o", "--output", default=None, metavar="FILE",
                              help="write the qualification report JSON here")
    exec_qualify.add_argument("--json", action="store_true",
                              help="print the report as JSON")
    evidence = sub.add_parser(
        "evidence", help="E32 sealed evidence: qualify supported workflow replay "
                         "in a clean environment and freeze historical runs")
    evidence_sub = evidence.add_subparsers(dest="evidence_command", required=True)
    ev_qualify = evidence_sub.add_parser(
        "qualify-replay", help="replay a sealed workflow bundle in a clean directory, "
                               "seal the independent verdict; exit 0 only when qualified")
    ev_qualify.add_argument("--bundle", required=True, metavar="FILE")
    ev_qualify.add_argument("--workflow-id", default="earth-mars-workflow", metavar="ID")
    ev_qualify.add_argument("-o", "--output", required=True, metavar="DIR",
                            help="directory for evidence-seal.json and replay-qualification.json")
    ev_qualify.add_argument("--json", action="store_true", help="print the qualification as JSON")
    ev_freeze = evidence_sub.add_parser(
        "freeze-run", help="freeze a workflow bundle into a digest-manifested directory "
                           "without overwriting differing bytes")
    ev_freeze.add_argument("--bundle", required=True, metavar="FILE")
    ev_freeze.add_argument("--workflow-id", default="earth-mars-workflow", metavar="ID")
    ev_freeze.add_argument("-o", "--output", required=True, metavar="DIR")
    ev_freeze.add_argument("--json", action="store_true", help="print the frozen run as JSON")
    ev_qualify_frozen = evidence_sub.add_parser(
        "qualify-frozen", help="verify a frozen run, replay a clean copy, verify it unchanged; "
                               "exit 0 only when qualified")
    ev_qualify_frozen.add_argument("--frozen", required=True, metavar="DIR")
    ev_qualify_frozen.add_argument("-o", "--output", required=True, metavar="DIR",
                                   help="directory for evidence-seal.json and replay-qualification.json")
    ev_qualify_frozen.add_argument("--json", action="store_true", help="print the qualification as JSON")

    release = sub.add_parser(
        "release-acceptance", help="E33-02: run the OrbitOpt 1.0 release acceptance gate "
                         "offline (guided Workbench flow, Earth-Mars workflow, inconclusive "
                         "and failed verdicts, sealed offline replay) and write "
                         "release-acceptance.json")
    release.add_argument("-o", "--output", required=True, metavar="DIR",
                         help="directory for release-acceptance.json")
    release.add_argument("--json", action="store_true", help="print the acceptance report as JSON")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.env_file is not None:
        from orbitopt.llm_env import load_env_file
        load_env_file(args.env_file)
    if args.command in (None, "app"):
        _cmd_app(args)
    elif args.command == "view":
        _cmd_view(args)
    elif args.command == "export":
        _cmd_export(args)
    elif args.command == "missions":
        _cmd_missions(args)
    elif args.command == "benchmarks":
        from orbitopt.verify.benchmarks import main as _benchmarks
        raise SystemExit(_benchmarks(["--json"] * args.json + list(args.keys)))
    elif args.command == "validate":
        _cmd_validate(args)
    elif args.command == "run":
        _cmd_run(args)
    elif args.command == "launch-window":
        _cmd_launch_window(args)
    elif args.command == "launch":
        _cmd_launch(args)
    elif args.command == "rendezvous":
        if args.rendezvous_command == "studio":
            _cmd_rendezvous_studio(args)
    elif args.command == "gnc":
        if args.gnc_command == "studio":
            _cmd_gnc_studio(args)
    elif args.command == "flight":
        _cmd_flight(args)
    elif args.command == "crossenv":
        from orbitopt.crossenv.__main__ import dispatch as _crossenv_dispatch
        raise SystemExit(_crossenv_dispatch(args))
    elif args.command == "optimization":
        _cmd_optimization(args)
    elif args.command == "agent":
        _cmd_agent(args)
    elif args.command == "plan":
        _cmd_plan(args)
    elif args.command == "transfer":
        _cmd_transfer(args)
    elif args.command == "env":
        _cmd_env(args)
    elif args.command == "cislunar":
        _cmd_cislunar(args)
    elif args.command == "execution":
        _cmd_execution(args)
    elif args.command == "evidence":
        _cmd_evidence(args)
    elif args.command == "release-acceptance":
        _cmd_release_acceptance(args)


def _cmd_plan(args):
    """`orbitopt plan draft|replan`: natural language to a reviewed mission plan (E18-04, E29-02)."""
    if getattr(args, "plan_command", None) == "replan":
        from orbitopt.mission.replanning import replan_plan_file

        summary = _e14_call(replan_plan_file, args.base, args.prompt_file, args.output,
                            _agent_provider(args), report=args.report)
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"{summary['outcome'].upper()} after {summary['attempts']} round(s), "
                  f"{summary['usage']['total']} tokens")
            if summary.get("needs_approval"):
                print("  material change: approval required (orbitopt.mission.approve_replan)")
            if summary["plan_path"]:
                print(f"  plan         {summary['plan_path']}  ({summary['plan_digest']})")
            for e in summary["errors"]:
                print(f"  error        {e['path'] or '/'}: [{e['code']}] {e['message']}")
            print(f"  report       {summary['report_path']}")
        raise SystemExit(0 if summary["accepted"] else 1)
    from orbitopt.mission.review import draft_plan_file

    summary = _e14_call(draft_plan_file, args.prompt_file, args.output, _agent_provider(args),
                        report=args.report)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"{summary['outcome'].upper()} after {summary['attempts']} round(s), "
              f"{summary['usage']['total']} tokens")
        if summary["plan_path"]:
            print(f"  plan         {summary['plan_path']}  ({summary['plan_digest']})")
            review = summary.get("review") or {}
            for row in review.get("applicability", []):
                print(f"  applicable   {row['stage_id']}: {row['status']} {row['tool_id'] or '-'}")
            for row in review.get("budgets", []):
                print(f"  budget       {row['kind']}: required {row['required']:g} "
                      f"[{row['status']}]")
        for q in summary["questions"]:
            print(f"  question     {q['text']}" + (f" ({q['about']})" if q.get("about") else ""))
        if summary["unsupported"]:
            print(f"  unsupported  {summary['unsupported']['category']}: {summary['unsupported']['explanation']}")
        for e in summary["errors"]:
            print(f"  error        {e['path'] or '/'}: [{e['code']}] {e['message']}")
        print(f"  report       {summary['report_path']}")
    raise SystemExit(0 if summary["accepted"] else 1)


def _cmd_transfer(args):
    """`orbitopt transfer ...`: the E19-04 no-code Earth-Mars workflow (E18 contract)."""
    import sys

    from orbitopt.astro.transfer import TransferCandidate, TransferContractError, TransferRequest
    from orbitopt.astro.workflow import (
        WORKFLOW_TOOLS, WorkflowError, approve_workflow_plan, build_workflow,
        compare_workflow_reports, replay_workflow_bundle, review_workflow_plan,
        run_workflow, write_workflow_bundle,
    )
    from orbitopt.mission.plan import InvalidPlanError, load_plan
    from orbitopt.mission.review import render_review_report
    from orbitopt.astro.screening import PromotionPolicy

    def _fail(exc):
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    try:
        if args.transfer_command == "build":
            draft = build_workflow(json.loads(Path(args.form).read_text(encoding="utf-8")))
            Path(args.plan).parent.mkdir(parents=True, exist_ok=True)
            Path(args.request).parent.mkdir(parents=True, exist_ok=True)
            Path(args.plan).write_text(json.dumps(draft.plan.to_dict(), indent=2) + "\n", encoding="utf-8")
            Path(args.request).write_text(json.dumps(draft.request.to_document(), indent=2) + "\n",
                                          encoding="utf-8")
            report = review_workflow_plan(draft.plan)
            if args.json:
                print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
            else:
                print(render_review_report(report))
                print(f"  plan     {args.plan}  ({draft.plan.digest()})")
                print(f"  request  {args.request}  ({draft.request.origin} -> {draft.request.destination})")
            raise SystemExit(0 if report.valid else 1)
        if args.transfer_command == "review":
            plan = load_plan(args.plan, supported_tools=WORKFLOW_TOOLS)
            report = review_workflow_plan(plan)
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True) if args.json
                  else render_review_report(report))
            raise SystemExit(0 if report.valid else 1)
        if args.transfer_command == "approve":
            plan = load_plan(args.plan, supported_tools=WORKFLOW_TOOLS)
            approved = approve_workflow_plan(plan, args.approver, args.approved_at,
                                             expected_digest=args.expected_digest)
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(approved.to_dict(), indent=2) + "\n", encoding="utf-8")
            print(f"approved {approved.id} digest {approved.digest()} -> {args.output}")
            raise SystemExit(0)
        if args.transfer_command == "run":
            plan = load_plan(args.plan, supported_tools=WORKFLOW_TOOLS)
            request = TransferRequest.from_document(json.loads(Path(args.request).read_text(encoding="utf-8")))
            candidates = None
            if args.candidates is not None:
                candidates = [TransferCandidate.from_document(doc) for doc in
                              json.loads(Path(args.candidates).read_text(encoding="utf-8"))]
            report = run_workflow(
                request, plan, candidates=candidates,
                policy=PromotionPolicy(require_high_fidelity=args.require_high_fidelity))
            write_workflow_bundle(report, plan, request, args.output)
            if args.json:
                print(json.dumps(report.to_document(), indent=2, sort_keys=True))
            else:
                print(f"{report.request_id}: digest {report.digest} "
                      f"promoted={len(report.promoted)} passed={report.passed}")
                print(f"  bundle: {args.output}")
            raise SystemExit(0 if report.passed else 1)
        if args.transfer_command == "replay":
            result = replay_workflow_bundle(args.bundle)
            if args.output is not None:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(
                    json.dumps(result.to_document(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if args.json:
                print(json.dumps(result.to_document(), indent=2, sort_keys=True))
            else:
                print(f"{result.request_id}: replay {result.verdict}")
                for check in result.checks:
                    print(f"  {'PASS' if check.passed else 'FAIL'} {check.name}"
                          + (f" -- {check.detail}" if check.detail else ""))
            raise SystemExit(0 if result.verdict == "passed" else 1)
        if args.transfer_command == "compare":
            from orbitopt.astro.workflow import WorkflowReport
            report_a = WorkflowReport.from_document(_cmd_transfer_load(args.a)["report"])
            report_b = WorkflowReport.from_document(_cmd_transfer_load(args.b)["report"])
            comparison = compare_workflow_reports(report_a, report_b)
            print(json.dumps(comparison.to_document(), indent=2, sort_keys=True) if args.json
                  else f"same_promoted={comparison.same_promoted} "
                       f"best_c3_delta={comparison.best_c3_delta!r} identical={comparison.identical}")
            raise SystemExit(0 if comparison.same_promoted else 1)
    except SystemExit:
        raise
    except (WorkflowError, InvalidPlanError, TransferContractError, KeyError, TypeError,
            OSError, ValueError, json.JSONDecodeError) as exc:
        _fail(exc)


def _cmd_transfer_load(path):
    """The parsed bundle document at ``path`` (CLI compare helper)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cmd_env(args):
    from orbitopt.environment import default_registry

    registry = default_registry()
    if args.env_command == "select":
        from orbitopt.environment.selection import (SelectionContext, selection_report,
                                                    selection_report_json)

        if args.foundation:
            from orbitopt.environment.adapters import TudatSpiceBackend, foundation_models
            for model in foundation_models(TudatSpiceBackend()):
                registry.register(model)
        context = SelectionContext(frame=args.frame, altitude_km=args.altitude_km,
                                   epoch_mjd2000=args.epoch_mjd2000)
        model_ids = None
        report = selection_report(registry, context)
        if args.stack:
            from orbitopt.environment import ForceModelStack
            doc = json.loads(Path(args.stack).read_text(encoding="utf-8"))
            stack = ForceModelStack.from_dict(registry, doc)   # legacy config replay, fail closed
            model_ids = [entry["model"] for entry in stack.to_dict()["entries"] if entry["enabled"]]
            report = selection_report(registry, context, model_ids=model_ids)
            report["stack"] = {"file": str(args.stack), "digest": stack.canonical_digest(),
                               "enabled": model_ids}
        print(selection_report_json(report, indent=args.indent))
    elif args.env_command == "replay":
        from orbitopt.viz.envcompare.compare import replay_experiment
        print(json.dumps(replay_experiment(args.directory), sort_keys=True))


def _cmd_cislunar(args):
    """`orbitopt cislunar run`: the E18-03 executor; exit 1 when a check fails."""
    import sys

    if args.cislunar_command == "verify":
        from orbitopt.cislunar.verification import VerificationError, replay_verification

        try:
            report = replay_verification(args.execution, args.output)
        except (VerificationError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            print(f"{report.case_id}: verdict {report.verdict} "
                  f"(execution {report.execution_digest})")
            for c in report.observables:
                print(f"  {c['classification'].upper():18} {c['name']}: "
                      f"difference={c['difference']!r} tolerance={c['tolerance']:g} "
                      f"numerical_uncertainty={c['numerical_uncertainty']!r}")
            print(f"  report: {Path(args.output) / 'verification.json'}")
        raise SystemExit(0 if report.verdict == "passed" else 1)
    if args.cislunar_command == "compare":
        from orbitopt.cislunar.comparison import (
            ComparisonConfig, ComparisonError, compare_candidates, write_comparison_report)

        try:
            report = compare_candidates(comparison_config=ComparisonConfig(
                seed=args.seed, scenario_n=args.scenario_n, sampler=args.sampler))
            path = write_comparison_report(report, args.output)
        except (ComparisonError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            print(f"{report.case_id}: digest {report.digest}")
            for arm in report.arms:
                q = arm["qualification"]
                print(f"  {arm['kind']:<12} x={arm['x']} qualification={q['status']} "
                      f"scope={q['scope']} verdicts={q['verdicts']}")
            print(f"  same_candidate={report.comparison['same_candidate']} "
                  f"robust_score_delta={report.comparison['robust_score_delta_risk_minus_nominal']!r}")
            print(f"  report: {path}")
        raise SystemExit(0 if all(a["qualification"]["status"] == "qualified"
                                   for a in report.arms) else 1)
    if args.cislunar_command != "run":
        return
    from orbitopt.cislunar.execution import (
        EXECUTOR_TOOLS,
        ExecutionConfig,
        ExecutionError,
        run_execution,
        write_execution_report,
    )
    from orbitopt.mission.plan import InvalidPlanError, load_plan
    try:
        plan = load_plan(args.plan, supported_tools=EXECUTOR_TOOLS) if args.plan else None
        config = ExecutionConfig(seed=args.seed, sweep_n=args.sweep_n,
                                 sweep_sampler=args.sweep_sampler)
        report = run_execution(plan=plan, config=config)
        path = write_execution_report(report, args.output)
    except (ExecutionError, InvalidPlanError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(f"{report.plan_id}: digest {report.digest}")
        print(f"  candidate    {report.candidate['solver_id']} x={report.candidate['x']} "
              f"({report.candidate['evaluations']} evaluations)")
        print(f"  propagation  {report.propagation['method']} final_state={report.propagation['final_state']} "
              f"jacobi_drift={report.propagation['jacobi_drift']:.3g}")
        print(f"  comparison   max_final_state_diff={report.model_comparison['max_final_state_diff']:.3g} "
              f"within_tolerances={report.model_comparison['within_tolerances']}")
        print(f"  sweep        {report.sweep['sampler']} n={report.sweep['n']} "
              f"max_jacobi_drift={report.sweep['summary']['jacobi_drift_max']:.3g}")
        for c in report.checks:
            print(f"  {'PASS' if c['passed'] else 'FAIL'} {c['name']}")
        print(f"  report: {path}")
    if not all(c["passed"] for c in report.checks):
        raise SystemExit(1)


def _cmd_execution(args):
    """`orbitopt execution assess|qualify`: E31-02 demand gate (stdlib only)."""
    import sys
    import tempfile

    from orbitopt.runtime.execution import ExecutionError, atomic_write_json
    from orbitopt.runtime.execution_remote import (SubprocessTransport, assess_demand,
                                           measure_local_capacity, qualify_remote)

    def _measure():
        return measure_local_capacity(jobs=args.jobs, workers_available=args.workers,
                                      arrival_rate=args.arrival_rate)

    queue_wait = list(getattr(args, "queue_wait", None) or ())
    if args.execution_command == "assess":
        try:
            assessment = assess_demand(_measure(), queue_wait_s=queue_wait)
        except ExecutionError as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        doc = assessment.to_dict()
        if args.output:
            atomic_write_json(args.output, doc, indent=1, sort_keys=True)
        if args.json:
            print(json.dumps(doc, indent=1, sort_keys=True))
        else:
            cap = doc["capacity"]
            print(f"remote demand: {'JUSTIFIED' if doc['justified'] else 'not justified'}")
            print(f"  mean service {cap['mean_service_s']:.3f}s, p95 {cap['p95_service_s']:.3f}s, "
                  f"throughput {cap['throughput_jobs_per_s']:.3f} jobs/s on {cap['workers_available']} workers")
            print(f"  utilization {cap['utilization']:.3f} at {cap['arrival_rate_jobs_per_s']:g} jobs/s")
            for reason in doc["reasons"]:
                print(f"  not justified: {reason}")
        raise SystemExit(0)
    # qualify
    try:
        assessment = assess_demand(_measure(), queue_wait_s=queue_wait)
        if args.worker_root:
            report = qualify_remote(transport=SubprocessTransport(args.worker_root),
                                    assessment=assessment, worker_root=args.worker_root)
        else:
            with tempfile.TemporaryDirectory(prefix="orbitopt-remote-") as tmp:
                report = qualify_remote(transport=SubprocessTransport(tmp), assessment=assessment,
                                        worker_root=tmp)
    except ExecutionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    doc = report.to_dict()
    if args.output:
        atomic_write_json(args.output, doc, indent=1, sort_keys=True)
    if args.json:
        print(json.dumps(doc, indent=1, sort_keys=True))
    else:
        print(f"remote qualification: {doc['verdict']}")
        for check in doc["checks"]:
            tag = "SKIP" if check.get("skipped") else ("PASS" if check["passed"] else "FAIL")
            print(f"  {tag} {check['name']}: {check['detail']}")
    raise SystemExit(0 if report.qualified else 1)


def _cmd_evidence(args):
    """`orbitopt evidence ...`: E32-02 replay qualification and freezing."""
    import sys

    from orbitopt.evidence import (
        ReplayError, freeze_run, qualify_frozen_run, qualify_replay,
    )
    from orbitopt.evidence.sealing import EvidenceError

    def _fail(exc):
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    try:
        if args.evidence_command == "qualify-replay":
            result = qualify_replay(args.bundle, workflow_id=args.workflow_id, out_dir=args.output)
            if args.json:
                print(json.dumps(result.to_document(), indent=2, sort_keys=True))
            else:
                print(f"{result.workflow_id}: replay {result.verdict} qualified={result.qualified}")
                for check in result.checks:
                    print(f"  {'PASS' if check.passed else 'FAIL'} {check.name}")
                for blocker in result.blockers:
                    print(f"  blocker: {blocker}")
                print(f"  seal: {result.seal_path}")
            raise SystemExit(0 if result.qualified else 1)
        if args.evidence_command == "freeze-run":
            frozen = freeze_run(args.bundle, args.output, workflow_id=args.workflow_id)
            if args.json:
                print(json.dumps(frozen.to_document(), indent=2, sort_keys=True))
            else:
                print(f"frozen {frozen.workflow_id} {frozen.bundle_digest} -> {args.output}")
            raise SystemExit(0)
        if args.evidence_command == "qualify-frozen":
            result = qualify_frozen_run(args.frozen, out_dir=args.output)
            if args.json:
                print(json.dumps(result.to_document(), indent=2, sort_keys=True))
            else:
                print(f"{result.workflow_id}: replay {result.verdict} qualified={result.qualified}")
                for blocker in result.blockers:
                    print(f"  blocker: {blocker}")
                print(f"  seal: {result.seal_path}")
            raise SystemExit(0 if result.qualified else 1)
    except SystemExit:
        raise
    except (ReplayError, EvidenceError, OSError, ValueError, json.JSONDecodeError) as exc:
        _fail(exc)


def _cmd_release_acceptance(args):
    """`orbitopt release-acceptance -o DIR`: E33-02 gate; exit 0 only when every check passes."""
    import sys

    from orbitopt.acceptance import (ACCEPTANCE_FILENAME, run_release_acceptance,
                                     write_acceptance_report)

    report = run_release_acceptance()
    path = Path(args.output) / ACCEPTANCE_FILENAME
    doc = write_acceptance_report(report, path)
    if args.json:
        print(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        for check in report.checks:
            print(f"{'PASS' if check.passed else 'FAIL'} {check.check_id}: {check.detail}")
        print(f"release acceptance {'passed' if report.passed else 'FAILED'} "
              f"(digest {report.digest}) -> {path}")
    raise SystemExit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
