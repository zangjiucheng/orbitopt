"""Mission Control, the viewer, and the commands on mission configs and registered missions."""
from __future__ import annotations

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


def _cmd_benchmarks(args):
    from orbitopt.verify.benchmarks import main as _benchmarks
    raise SystemExit(_benchmarks(["--json"] * args.json + list(args.keys)))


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
    from orbitopt.hifi.report import RESULT_PASSED, format_status, status_result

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


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
    mission_ids = ", ".join(m.id for m in list_missions())

    app = sub.add_parser("app", help="launch the Mission Control desktop app (default)")
    app.set_defaults(handler=_cmd_app)

    view = sub.add_parser("view", help="open the single-scene 3D viewer")
    view.add_argument("scene", nargs="?", default="solar-system",
                      help=f"a mission id ({mission_ids}), path/to/mission.yaml or path/to/scene.json")
    view.set_defaults(handler=_cmd_view)

    export = sub.add_parser("export", help="write a mission's SceneData JSON to a file")
    export.add_argument("scene", help=f"a mission id ({mission_ids})")
    export.add_argument("-o", "--output", help="output path (default: <scene>.json)")
    export.set_defaults(handler=_cmd_export)

    missions = sub.add_parser("missions", help="list every registered mission id (built-in + plugins)")
    missions.set_defaults(handler=_cmd_missions)

    bench = sub.add_parser("benchmarks",
                           help="physics benchmark scenarios against public reference data / "
                                "analytic solutions (expected values + tolerances; exit 1 on fail)")
    bench.add_argument("--json", action="store_true", help="print the results as JSON")
    bench.add_argument("keys", nargs="*", metavar="KEY",
                       help="benchmark keys to run (default: all of kepler_two_body, "
                            "j2_secular_drift, starship_booster_catch)")
    bench.set_defaults(handler=_cmd_benchmarks)

    validate = sub.add_parser("validate", help="schema-check a mission config file (no compute)")
    validate.add_argument("config", help="path to a mission config YAML/JSON file")
    validate.set_defaults(handler=_cmd_validate)

    run = sub.add_parser("run", help="validate, run, and export a mission config to a scene file")
    run.add_argument("config", help="path to a mission config YAML/JSON file")
    run.add_argument("-o", "--out", help="output scene path (default: the config's output.scene_file)")
    run.add_argument("--skip-verify", action="store_true",
                     help="skip the high-fidelity result verification (faster, less trustworthy)")
    run.set_defaults(handler=_cmd_run)
