"""``transfer``, ``env``, ``cislunar``, ``execution`` and ``evidence``: deterministic runs written as sealed reports."""
from __future__ import annotations

import json
from pathlib import Path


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


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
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
    transfer.set_defaults(handler=_cmd_transfer)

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
    env.set_defaults(handler=_cmd_env)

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
    cislunar.set_defaults(handler=_cmd_cislunar)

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
    execution.set_defaults(handler=_cmd_execution)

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
    evidence.set_defaults(handler=_cmd_evidence)

    release = sub.add_parser(
        "release-acceptance", help="E33-02: run the OrbitOpt 1.0 release acceptance gate "
                         "offline (guided Workbench flow, Earth-Mars workflow, inconclusive "
                         "and failed verdicts, sealed offline replay) and write "
                         "release-acceptance.json")
    release.add_argument("-o", "--output", required=True, metavar="DIR",
                         help="directory for release-acceptance.json")
    release.add_argument("--json", action="store_true", help="print the acceptance report as JSON")
    release.set_defaults(handler=_cmd_release_acceptance)
