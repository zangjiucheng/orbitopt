"""``rendezvous studio`` and ``gnc studio``: sealed runs replayed as Flight Lab run directories."""
from __future__ import annotations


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


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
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
    rendezvous_studio.set_defaults(handler=_cmd_rendezvous_studio)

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
    gnc_studio.set_defaults(handler=_cmd_gnc_studio)
