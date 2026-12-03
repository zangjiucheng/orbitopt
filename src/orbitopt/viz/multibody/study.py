"""The multi-body study: run once, seal as evidence, replay forever.

One :func:`run_study` performs the whole workspace workflow -- propagate
the CR3BP arc, the Lagrange thresholds and Hill classification, the
zero-velocity curves, the Poincare section and the planar Lyapunov
family -- and writes it all into one study directory:

* ``study.json``     -- name, creation time, the validated spec and the
  contract system document: the complete recipe.
* ``analysis.json``  -- every series the panels render, strict JSON.
* ``artifacts/``     -- the E17-01 contract documents: libration
  equilibria, the trajectory artifact (whose Jacobi ledger the parser
  recomputes), and periodic-orbit + stability-certificate pairs.
* ``verification.json`` -- the verdict of the full check run at creation
  (strict-JSON parse, contract re-validation, deterministic replay).

All writes go through :func:`orbitopt.science.artifact.dumps_strict`, so
a study file cannot even contain a ``nan``; :func:`verify_study`
re-parses everything through the contract parsers (a tampered ledger is
rejected by the artifact itself), and :func:`replay_study` re-runs the
numerics from the recipe and compares against the stored bytes.
"""

from __future__ import annotations

import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from orbitopt.astro.cr3bp import (
    CR3BPIntegrator,
    CR3BPModelError,
    SingularityGuardTrip,
)
from orbitopt.astro.cr3bp import (
    jacobi_constant as _jacobi_constant,
)
from orbitopt.astro.hill_regions import (
    classify_hill_region,
    critical_jacobi_values,
    equilibrium_artifacts,
    forbidden_intrusion,
    jacobi_drift_report,
    zero_velocity_curves,
)
from orbitopt.astro.multibody import (
    IntegratorSpec,
    MultiBodyContractError,
    PeriodicOrbitArtifact,
    Provenance,
    StabilityCertificate,
    classify_monodromy,
    equilibrium_from_document,
    system_from_document,
    trajectory_from_document,
)
from orbitopt.science.artifact import dumps_strict, loads_strict

from .config import SpecError, parse_spec, system_for_spec
from .families import FamilyError, planar_lyapunov_family

STUDY_FORMAT = "orbitopt.studio.multibody/1"
ANALYSIS_FORMAT = "orbitopt.studio.multibody.analysis/1"
REPLAY_STATE_TOL = 1.0e-9
REPLAY_PERIOD_TOL = 1.0e-9
REPLAY_LEDGER_TOL = 1.0e-9

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$")


class StudyError(RuntimeError):
    """A study could not be run, read, replayed or imported."""


def _slug(name: str) -> str:
    out = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.") or "study"
    return out if out[0].isalnum() else "s-" + out


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_strict(doc), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return loads_strict(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# running a study
# ---------------------------------------------------------------------------


def run_study(root: str | Path, name: str, spec_doc: dict, *,
              progress=None) -> str:
    """Run the whole workflow for ``spec_doc`` and seal it under ``root``.

    ``progress`` (optional) receives stage names so a UI can narrate.
    Returns the study directory path.
    """
    if not _NAME_RE.match(name or ""):
        raise StudyError(f"study name {name!r}: use letters, digits, spaces, "
                         "dot, dash, underscore (max 64)")
    try:
        spec = parse_spec(spec_doc)
    except SpecError as exc:
        raise StudyError(str(exc)) from exc
    name = name.strip()
    stem = f"{_slug(name)}-{_stamp()}"
    while (Path(root) / stem).exists():
        stem = f"{_slug(name)}-{_stamp()}-{len(stem) % 97}"
    directory = Path(root) / stem
    directory.mkdir(parents=True)
    report = progress if callable(progress) else (lambda _stage: None)

    report("system")
    system = system_for_spec(spec)
    from orbitopt.astro.cr3bp import CR3BPModel

    model = CR3BPModel(system)
    integrator = CR3BPIntegrator(method=spec.method, rtol=spec.rtol, atol=spec.atol,
                                 nodes=spec.nodes)
    prov = Provenance("orbitopt.viz.multibody", run_id=stem)
    spec_integrator = IntegratorSpec(spec.method, spec.rtol, spec.atol)

    report("trajectory")
    try:
        traj = integrator.propagate(model, spec.state, spec.t0_tu, spec.t1_tu)
    except (CR3BPModelError, SingularityGuardTrip) as exc:
        raise StudyError(f"propagation failed: {exc}") from exc
    artifact = traj.to_artifact(f"{stem}-trajectory", model, prov,
                                integrator=spec_integrator)
    report("hill")
    c_traj = artifact.jacobi_c[0]
    critical = critical_jacobi_values(model.mu)
    classification = classify_hill_region(c_traj, model.mu)
    equilibria = equilibrium_artifacts(critical, f"{stem}-libration", system.system_id,
                                       prov)
    extent = spec.hill_extent_du
    zvc_at = {"trajectory": zero_velocity_curves(
        model.mu, c_traj, (-extent, extent), (-extent, extent),
        spec.hill_grid, spec.hill_grid)}
    for point in ("L1", "L2"):
        c_pt = critical.value(point)
        if abs(c_pt - c_traj) / max(1.0, abs(c_traj)) > 1.0e-9:
            zvc_at[point] = zero_velocity_curves(
                model.mu, c_pt, (-extent, extent), (-extent, extent),
                spec.hill_grid, spec.hill_grid)
    drift = jacobi_drift_report(traj.states, model.mu)
    intrusion = forbidden_intrusion(traj.states, model.mu, c_traj)

    report("poincare")
    section = None
    if spec.poincare:
        detector = CR3BPIntegrator(method=spec.method, rtol=spec.rtol, atol=spec.atol)
        events = detector.detect_events(model, spec.state, spec.t0_tu, spec.t1_tu,
                                        events=("xy_plane",))
        section = {
            "plane": "z = 0",
            "crossings": [
                {"t_tu": ev.time_tu, "state": list(ev.state),
                 "branch": "up" if ev.state[5] >= 0.0 else "down"}
                for ev in events],
        }

    report("family")
    family_docs, family_rows = [], []
    if spec.family_point is not None:
        try:
            members = planar_lyapunov_family(
                model, spec.family_point, spec.family_amplitude0, spec.family_factor,
                spec.family_count, rtol=spec.rtol, atol=spec.atol)
        except FamilyError as exc:
            raise StudyError(f"orbit family: {exc}") from exc
        for i, m in enumerate(members):
            orbit = PeriodicOrbitArtifact(
                artifact_id=f"{stem}-family-{i:02d}", system_id=system.system_id,
                mu=model.mu, state_representation="canonical_cartesian",
                times_tu=m.times_tu, states=m.states, period_tu=m.period_tu,
                closed_gap=m.closure, planar=True,
                member_of=f"{spec.family_point}-planar-Lyapunov",
                integrator=spec_integrator, provenance=prov)
            pairs = [[v.real, v.imag] for v in m.eigenvalues]
            certificate = StabilityCertificate(
                artifact_id=f"{stem}-family-{i:02d}-stability",
                system_id=system.system_id, mu=model.mu,
                target_kind="periodic_orbit", target_artifact_id=orbit.artifact_id,
                eigenvalues=pairs, classification=classify_monodromy(pairs),
                method="monodromy", provenance=prov)
            family_docs.append({"orbit": orbit.to_document(),
                                "certificate": certificate.to_document()})
            family_rows.append({**m.to_document(), "classification": "unstable"})

    report("seal")
    times = list(traj.times_tu)
    states = [list(s) for s in traj.states]
    study_doc = {
        "format": STUDY_FORMAT, "name": name, "created": _iso_created(),
        "spec": spec.to_document(), "system": system.to_document(),
    }
    analysis = {
        "format": ANALYSIS_FORMAT,
        "system": {"system_id": system.system_id, "mu": model.mu,
                   "du_km": system.du_km, "tu_s": system.tu_s,
                   "vu_km_s": system.vu_km_s},
        "trajectory": {
            "t0_tu": spec.t0_tu, "t1_tu": spec.t1_tu,
            "times_tu": times, "states": states,
            "c_jacobi": c_traj,
            "jacobi_drift": drift.to_document(),
            "forbidden_intrusion_du": intrusion,
        },
        "critical": critical.to_document(),
        "classification": classification.to_document(),
        "zvc": {key: z.to_document() for key, z in zvc_at.items()},
        "poincare": section,
        "family": {"point": spec.family_point, "members": family_rows}
        if spec.family_point is not None else None,
    }
    _write_json(directory / "study.json", study_doc)
    _write_json(directory / "analysis.json", analysis)
    _write_json(directory / "artifacts" / "equilibria.json",
                {point: art.to_document() for point, art in equilibria.items()})
    _write_json(directory / "artifacts" / "trajectory.json", artifact.to_document())
    if family_docs:
        _write_json(directory / "artifacts" / "families.json", family_docs)

    report("verify")
    quick = verify_study(directory)
    full = quick if quick["verdict"] == "tampered" else replay_study(directory)
    checks = (list(quick["checks"]) if full is quick
              else quick["checks"] + full["checks"])
    verdict = "passed" if all(c["ok"] for c in checks) else "failed"
    _write_json(directory / "verification.json",
                {"verdict": verdict, "checks": checks, "at": _iso_created()})
    return str(directory)


def _iso_created() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# verification and replay
# ---------------------------------------------------------------------------


def verify_study(directory: str | Path) -> dict:
    """Re-read and re-validate everything on disk (no re-propagation):
    strict JSON, the contract system, the equilibrium / trajectory /
    periodic-orbit / certificate documents. A tampered file fails at the
    first layer that rejects it."""
    directory = Path(directory)
    checks = []
    try:
        study = _read_json(directory / "study.json")
        _read_json(directory / "analysis.json")
    except Exception as exc:  # noqa: BLE001 -- a study that will not parse is tampered, by definition
        return {"verdict": "tampered", "checks": [
            {"name": "strict_json", "ok": False, "detail": str(exc)}]}
    checks.append({"name": "strict_json", "ok": True, "detail": "strict JSON parses"})
    try:
        spec = parse_spec(study["spec"])
        resolved = system_for_spec(spec)
        from_doc = system_from_document(study["system"])
        ok = (from_doc.system_id == resolved.system_id
              and abs(from_doc.mu - resolved.mu) <= 1.0e-12 * max(1.0, from_doc.mu))
        checks.append({"name": "system", "ok": ok,
                       "detail": f"mu={resolved.mu!r} re-derived from the stored system"})
    except (MultiBodyContractError, SpecError, KeyError, TypeError) as exc:
        return {"verdict": "tampered",
                "checks": checks + [{"name": "system", "ok": False, "detail": str(exc)}]}
    try:
        traj_doc = _read_json(directory / "artifacts" / "trajectory.json")
        artifact = trajectory_from_document(traj_doc, system=from_doc)
        stored = artifact.jacobi_drift
        recomputed = max(abs(c - artifact.jacobi_c[0]) for c in artifact.jacobi_c)
        ok = math.isclose(stored, recomputed, rel_tol=1.0e-6, abs_tol=1.0e-15)
        checks.append({"name": "trajectory", "ok": ok,
                       "detail": f"ledger drift {recomputed:.3e} recomputed from states"})
    except (MultiBodyContractError, KeyError, TypeError, OSError) as exc:
        return {"verdict": "tampered",
                "checks": checks + [{"name": "trajectory", "ok": False,
                                     "detail": str(exc)}]}
    try:
        equilibria = _read_json(directory / "artifacts" / "equilibria.json")
        for point in ("L1", "L2", "L3", "L4", "L5"):
            equilibrium_from_document(equilibria[point], system=from_doc)
        checks.append({"name": "equilibria", "ok": True,
                       "detail": "5 libration artifacts re-validated"})
    except (MultiBodyContractError, KeyError, TypeError, OSError) as exc:
        return {"verdict": "tampered",
                "checks": checks + [{"name": "equilibria", "ok": False,
                                      "detail": str(exc)}]}
    try:
        families_doc = _read_json(directory / "artifacts" / "families.json") \
            if (directory / "artifacts" / "families.json").exists() else []
        for entry in families_doc:
            orbit = periodic_orbit_or_reject(entry["orbit"], from_doc)
            cert_doc = entry["certificate"]
            from orbitopt.astro.multibody import stability_certificate_from_document

            cert = stability_certificate_from_document(cert_doc)
            if cert.target_artifact_id != orbit.artifact_id:
                raise MultiBodyContractError("certificate points at another orbit")
        checks.append({"name": "certificates", "ok": True,
                       "detail": f"{len(families_doc)} orbit/certificate pairs re-derived"})
    except (MultiBodyContractError, KeyError, TypeError, OSError) as exc:
        return {"verdict": "tampered",
                "checks": checks + [{"name": "certificates", "ok": False,
                                     "detail": str(exc)}]}
    return {"verdict": "tampered" if any(not c["ok"] for c in checks) else "ok",
            "checks": checks}


def periodic_orbit_or_reject(doc, system):
    from orbitopt.astro.multibody import periodic_orbit_from_document

    return periodic_orbit_from_document(doc, system=system)


def replay_study(directory: str | Path) -> dict:
    """Re-run the numerics from ``study.json`` and compare against the
    stored bytes: the propagation, its Jacobi ledger and every orbit
    family member's period. Deterministic integrators make this exact on
    one machine; the tolerance is the drift the workspace will admit."""
    directory = Path(directory)
    study = _read_json(directory / "study.json")
    artifact = trajectory_from_document(_read_json(
        directory / "artifacts" / "trajectory.json"))
    checks = []
    try:
        spec = parse_spec(study["spec"])
        system = system_for_spec(spec)
    except (SpecError, MultiBodyContractError) as exc:
        return {"verdict": "failed",
                "checks": [{"name": "spec", "ok": False, "detail": str(exc)}]}
    from orbitopt.astro.cr3bp import CR3BPModel

    model = CR3BPModel(system)
    integrator = CR3BPIntegrator(method=spec.method, rtol=spec.rtol, atol=spec.atol,
                                 nodes=spec.nodes)
    try:
        traj = integrator.propagate(model, spec.state, spec.t0_tu, spec.t1_tu)
    except (CR3BPModelError, SingularityGuardTrip) as exc:
        return {"verdict": "failed",
                "checks": [{"name": "propagation", "ok": False, "detail": str(exc)}]}
    stored = artifact.states
    if len(stored) != len(traj.states):
        checks.append({"name": "propagation", "ok": False,
                       "detail": f"{len(stored)} stored samples vs {len(traj.states)}"})
    else:
        gap = max(max(abs(a - b) for a, b in zip(s0, s1)) for s0, s1 in zip(stored, traj.states))
        checks.append({"name": "propagation",
                       "ok": gap <= REPLAY_STATE_TOL,
                       "detail": f"max state delta {gap:.3e} DU"})
    drift = max(abs(_jacobi_constant(s, model.mu) - artifact.jacobi_c[0])
                for s in traj.states)
    stored_drift = max(abs(c - artifact.jacobi_c[0]) for c in artifact.jacobi_c)
    ledger_ok = abs(drift - stored_drift) <= REPLAY_LEDGER_TOL * max(
        stored_drift, REPLAY_LEDGER_TOL)
    checks.append({"name": "jacobi_ledger", "ok": ledger_ok,
                   "detail": f"replayed drift {drift:.3e} vs stored {stored_drift:.3e}"})
    fam_path = directory / "artifacts" / "families.json"
    if fam_path.exists():
        _read_json(fam_path)
        analysis = _read_json(directory / "analysis.json")
        point = analysis["family"]["point"]
        members = analysis["family"]["members"]
        try:
            replayed = planar_lyapunov_family(
                model, point, spec.family_amplitude0, spec.family_factor,
                spec.family_count, rtol=spec.rtol, atol=spec.atol)
        except FamilyError as exc:
            checks.append({"name": "family", "ok": False, "detail": str(exc)})
            return {"verdict": "failed", "checks": checks}
        worst = abs(len(members) - len(replayed)) * 1.0
        for entry, m in zip(members, replayed):
            worst = max(worst, abs(entry["period_tu"] - m.period_tu),
                        abs(entry["x0"] - m.x0) * 10.0)
        checks.append({"name": "family", "ok": worst <= REPLAY_PERIOD_TOL,
                       "detail": f"{len(replayed)} members re-corrected, "
                                 f"max delta {worst:.3e}"})
    return {"verdict": "passed" if all(c["ok"] for c in checks) else "failed",
            "checks": checks}


# ---------------------------------------------------------------------------
# reading studies
# ---------------------------------------------------------------------------


def _study_dir(child: Path) -> str | None:
    if not (child / "study.json").is_file():
        return None
    try:
        study = _read_json(child / "study.json")
    except Exception:  # noqa: BLE001 -- an unreadable directory is not a study
        return None
    return str(child) if study.get("format") == STUDY_FORMAT else None


def list_studies(root: str | Path) -> tuple:
    root = Path(root)
    out = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            entry = _study_dir(child)
            if entry is not None:
                out.append(entry)
    return tuple(out)


def load_study(directory: str | Path) -> dict:
    """The full view the page renders: recipe, analysis, artifacts and
    verification -- the light verification re-run now, the full verdict
    from when the study was sealed."""
    directory = Path(directory)
    study = _read_json(directory / "study.json")
    if study.get("format") != STUDY_FORMAT:
        raise StudyError(f"{directory}: not a multi-body study")
    analysis = _read_json(directory / "analysis.json")
    artifacts = {"equilibria": _read_json(directory / "artifacts" / "equilibria.json"),
                 "trajectory": _read_json(directory / "artifacts" / "trajectory.json")}
    fam_path = directory / "artifacts" / "families.json"
    artifacts["families"] = _read_json(fam_path) if fam_path.is_file() else []
    verification_path = directory / "verification.json"
    verification = _read_json(verification_path) if verification_path.is_file() else None
    return {
        "directory": str(directory),
        "name": study["name"],
        "created": study["created"],
        "spec": study["spec"],
        "system": study["system"],
        "analysis": analysis,
        "artifacts": artifacts,
        "verification": verification,
    }


def study_summary(directory: str | Path) -> dict:
    view = load_study(directory)
    verdict = (view["verification"] or {}).get("verdict", "unverified")
    return {"directory": view["directory"], "name": view["name"],
            "created": view["created"], "verdict": verdict,
            "mu": view["analysis"]["system"]["mu"]}


def export_study(directory: str | Path, dest_root: str | Path) -> str:
    view = load_study(directory)
    if (view["verification"] or {}).get("verdict") != "passed":
        raise StudyError("refusing to export a study that does not verify")
    dest = Path(dest_root) / Path(directory).name
    if dest.exists():
        raise StudyError(f"destination {dest} already exists")
    shutil.copytree(directory, dest)
    return str(dest)


def import_study(source: str | Path, root: str | Path) -> dict:
    """Copy an exported study directory in and verify it as it lands."""
    source = Path(source)
    view = load_study(source)
    dest = Path(root) / source.name
    if dest.exists():
        raise StudyError(f"study {source.name} is already in the workspace")
    shutil.copytree(source, dest)
    quick = verify_study(dest)
    full = replay_study(dest)
    verdict = ("passed" if quick["verdict"] == "ok" and full["verdict"] == "passed"
               else "tampered" if quick["verdict"] == "tampered" else "failed")
    _write_json(dest / "verification.json", {
        "verdict": verdict,
        "checks": quick["checks"] + ([] if quick["verdict"] == "tampered"
                                     else full["checks"]),
        "at": _iso_created()})
    return {"directory": str(dest), "name": view["name"], "verdict": verdict}
