"""``launch-window`` and ``launch``."""
from __future__ import annotations

import json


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


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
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
    lw.set_defaults(handler=_cmd_launch_window)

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
    launch.set_defaults(handler=_cmd_launch)
