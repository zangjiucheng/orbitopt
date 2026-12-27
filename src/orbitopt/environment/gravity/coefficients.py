"""Gravity field coefficient files: an ICGEM ``.gfc`` reader and catalogue.

A :class:`GravityField` is one spherical-harmonic potential model as
published in ICGEM "Gravity File C" format (EGM2008, JGL100K1, JGM50C01,
...): the ``key L M C S`` table plus the two constants every harmonic
needs -- GM and the reference radius -- and the provenance the header
carries (model name, body, tide system, citation block).

The reader is deliberately strict where it matters (fail-closed): the
file must be ``norm fully_normalized`` -- the one normalisation this
package's Legendre recursion produces -- and the degree-0 ``C00`` row must
be exactly 1. It is deliberately forgiving about the dialect differences
between real published files: both the ``earth_gravity_constant`` (older
Earth products) and ``gravity_constant`` (newer / non-Earth) header keys,
``D``/``d`` exponents as well as ``E``/``e``, a ``body`` key that may be
absent (defaults to earth), coefficient rows starting above degree 1
(EGM2008 omits the degree-1 geocentre rows -- filled with zeros), and any
header keys it does not model (ignored, never fatal).

Every bundled catalogue file is shipped with a ``.gfc.json`` sidecar
recording its SHA-256, source URL and citation; :func:`load_catalog_field`
verifies the digest before returning the field, so a truncated or tampered
data file fails closed instead of silently perturbing orbits.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from importlib.resources import files

from ..errors import SpaceEnvironmentError

#: Bodies whose rotation into a body-fixed frame this package defines.
SUPPORTED_BODIES = ("earth", "moon", "mars", "venus", "mercury")

_HEADER_KEYS = ("product_type", "modelname", "earth_gravity_constant", "gravity_constant",
                "radius", "max_degree", "max_order", "errors", "norm", "tide_system", "body",
                "wrt", "reference", "epoch")

#: The fully-normalized degree-2 order-0 scaling, S(2,0) = sqrt(5): the
#: unnormalized C20 is S(2,0) * Cbar20 and the classical J2 = -C20, the
#: relation published as EGM2008's "un-normalized J2 = 1.08262668e-3".
_S20 = math.sqrt(5.0)


def _to_float(token: str, where: str) -> float:
    value = token.replace("d", "e").replace("D", "E")
    try:
        out = float(value)
    except ValueError:
        raise SpaceEnvironmentError(f"{where}: {token!r} is not a number") from None
    if not math.isfinite(out):
        raise SpaceEnvironmentError(f"{where}: {token!r} is not finite")
    return out


def _parse_gfc_text(text: str, where: str) -> tuple:
    """Return ``(header: dict, coefficients: dict[(L, M) -> (C, S)], citation)``."""
    header: dict[str, str] = {}
    coefficients: dict[tuple[int, int], tuple[float, float]] = {}
    citation_lines: list[str] = []
    seen_key = False
    seen_coeff = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        first = parts[0].lower()
        if first in _HEADER_KEYS:
            header[first] = parts[1] if len(parts) > 1 else ""
            continue
        if first == "key":
            seen_key = True
            continue
        if first in ("gfc", "grv", "gct", "grd") and seen_key and len(parts) >= 5:
            try:
                degree, order = int(parts[1]), int(parts[2])
            except ValueError:
                raise SpaceEnvironmentError(f"{where}: coefficient row has non-integer L/M: {stripped!r}") from None
            if degree < 0 or order < 0 or order > degree:
                raise SpaceEnvironmentError(f"{where}: coefficient row violates 0 <= M <= L: {stripped!r}")
            c = _to_float(parts[3], where)
            s = _to_float(parts[4], where)
            if (degree, order) in coefficients:
                raise SpaceEnvironmentError(f"{where}: duplicate coefficient row L={degree} M={order}")
            coefficients[(degree, order)] = (c, s)
            seen_coeff = True
            continue
        if not seen_coeff and not header:
            if not stripped.startswith("*"):
                citation_lines.append(stripped)
    return header, coefficients, " ".join(citation_lines)[:800]


@dataclass(frozen=True)
class GravityField:
    """One spherical-harmonic gravity field, fully normalized, complete to
    degree ``n_max`` (coefficients kept per (n, m) with m <= n).

    ``c_nm`` / ``s_nm`` are row-major tables (``c_nm[n][m]``); missing
    rows -- including every degree-1 row in EGM2008-style Earth files --
    are loaded as zero. ``gm_m3_s2`` and ``radius_m`` come from the file,
    not from package constants: a field's own constants define its
    normalization and must travel with it.
    """

    name: str
    body: str
    gm_m3_s2: float
    radius_m: float
    n_max: int
    tide_system: str
    citation: str
    c_nm: tuple
    s_nm: tuple
    source: str = ""
    retrieved_utc: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise SpaceEnvironmentError("gravity field name is blank")
        if self.body not in SUPPORTED_BODIES:
            raise SpaceEnvironmentError(f"gravity field {self.name}: body {self.body!r} not in {SUPPORTED_BODIES}")
        for attr in ("gm_m3_s2", "radius_m"):
            value = getattr(self, attr)
            if not math.isfinite(value) or value <= 0.0:
                raise SpaceEnvironmentError(f"gravity field {self.name}: {attr}={value!r} must be positive")
        if self.n_max < 0:
            raise SpaceEnvironmentError(f"gravity field {self.name}: n_max={self.n_max} must be >= 0")
        c, s = _validated_table(self.c_nm, self.s_nm, self.n_max, self.name)
        object.__setattr__(self, "c_nm", c)
        object.__setattr__(self, "s_nm", s)

    @property
    def m_max(self) -> int:
        """The largest order with a nonzero coefficient anywhere."""
        for m in range(self.n_max, -1, -1):
            for n in range(m, self.n_max + 1):
                if self.c_nm[n][m] != 0.0 or self.s_nm[n][m] != 0.0:
                    return m
        return 0

    @property
    def j2_unnormalized(self) -> float:
        """The classical unnormalized J2 implied by the field's Cbar20."""
        c20 = self.c_nm[2][0] if self.n_max >= 2 else 0.0
        return -_S20 * c20

    def truncated(self, n_max: int, m_max: int | None = None) -> "GravityField":
        """A copy complete to degree ``n_max`` and order ``m_max`` (rows
        beyond zeroed; constants, name and provenance unchanged)."""
        m_cap = n_max if m_max is None else m_max
        if m_cap > n_max:
            raise SpaceEnvironmentError(
                f"cannot truncate {self.name} to m_max={m_cap} > n_max={n_max}")
        if n_max > self.n_max or m_cap > self.n_max:
            raise SpaceEnvironmentError(
                f"cannot truncate {self.name} (n_max={self.n_max}) to n_max={n_max}, m_max={m_cap}")
        c = [[0.0] * (n + 1) for n in range(n_max + 1)]
        s = [[0.0] * (n + 1) for n in range(n_max + 1)]
        for n in range(0, n_max + 1):
            for m in range(0, min(n, m_cap) + 1):
                c[n][m] = self.c_nm[n][m]
                s[n][m] = self.s_nm[n][m]
        return GravityField(name=self.name, body=self.body, gm_m3_s2=self.gm_m3_s2,
                            radius_m=self.radius_m, n_max=n_max, tide_system=self.tide_system,
                            citation=self.citation, c_nm=c, s_nm=s, source=self.source)


def _validated_table(c_nm, s_nm, n_max, name):
    c = tuple(tuple(float(v) for v in row) for row in c_nm)
    s = tuple(tuple(float(v) for v in row) for row in s_nm)
    if len(c) != n_max + 1 or any(len(c[n]) != n + 1 for n in range(n_max + 1)):
        raise SpaceEnvironmentError(f"gravity field {name}: c table is not triangular to n_max={n_max}")
    if len(s) != n_max + 1 or any(len(s[n]) != n + 1 for n in range(n_max + 1)):
        raise SpaceEnvironmentError(f"gravity field {name}: s table is not triangular to n_max={n_max}")
    for row in c + s:
        if any(not math.isfinite(v) for v in row):
            raise SpaceEnvironmentError(f"gravity field {name}: non-finite coefficient")
    if c[0][0] != 1.0:
        raise SpaceEnvironmentError(
            f"gravity field {name}: C00 must be exactly 1 for a fully normalized field, got {c[0][0]!r}")
    return c, s


def _field_from_text(text: str, where: str, name: str | None = None) -> GravityField:
    header, coefficients, citation = _parse_gfc_text(text, where)
    gm = header.get("earth_gravity_constant", header.get("gravity_constant"))
    if gm is None:
        raise SpaceEnvironmentError(f"{where}: no gravity_constant / earth_gravity_constant in header")
    if "radius" not in header:
        raise SpaceEnvironmentError(f"{where}: no radius in header")
    if "max_degree" not in header:
        raise SpaceEnvironmentError(f"{where}: no max_degree in header")
    norm = header.get("norm", "").lower()
    if norm != "fully_normalized":
        raise SpaceEnvironmentError(
            f"{where}: norm={norm!r}: orbitopt reads fully_normalized (4-pi, ICGEM) files only")
    try:
        declared = int(header["max_degree"])
    except ValueError:
        raise SpaceEnvironmentError(f"{where}: max_degree={header['max_degree']!r} is not an integer") from None
    c_nm = [[0.0] * (n + 1) for n in range(declared + 1)]
    s_nm = [[0.0] * (n + 1) for n in range(declared + 1)]
    for (degree, order), (c, s) in coefficients.items():
        if degree <= declared:
            c_nm[degree][order] = c
            s_nm[degree][order] = s
    return GravityField(name=name or header.get("modelname") or os.path.basename(where),
                        body=header.get("body", "earth").lower(),
                        gm_m3_s2=_to_float(gm, where), radius_m=_to_float(header["radius"], where),
                        n_max=declared, tide_system=header.get("tide_system", ""),
                        citation=citation or where, c_nm=c_nm, s_nm=s_nm, source=os.path.abspath(where))


def load_gfc(path, name: str | None = None) -> GravityField:
    """Read one ICGEM ``.gfc`` file from a filesystem path.

    The returned field's ``n_max`` is the file's ``max_degree``; use
    :meth:`GravityField.truncated` to model a smaller degree/order.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    return _field_from_text(text, str(path), name=name)


# ---------------------------------------------------------------------------
# bundled catalogue
# ---------------------------------------------------------------------------


def _data_dir():
    return files("orbitopt").joinpath("data", "gravity")


def catalog_field_ids() -> tuple:
    """Every bundled gravity field id (the catalogue file stem)."""
    directory = _data_dir()
    return tuple(sorted(p.name[:-len(".gfc")] for p in directory.iterdir()
                        if p.name.endswith(".gfc")))


def load_catalog_field(field_id: str) -> GravityField:
    """Load a bundled catalogue field, verifying its sidecar SHA-256.

    Fail-closed: a missing id, a missing sidecar, a sidecar without a
    ``license`` statement, a byte-size mismatch or a digest mismatch raise
    instead of returning an unverified field -- the
    catalogue is the provenance boundary between "EGM2008" as a word and
    the actual NGA coefficient table.
    """
    if not isinstance(field_id, str) or not field_id.replace(".", "").replace("-", "").replace("_", "").isalnum():
        raise SpaceEnvironmentError(f"gravity catalogue id {field_id!r} is not a file stem")
    directory = _data_dir()
    gfc = directory.joinpath(field_id + ".gfc")
    try:
        raw = gfc.read_bytes()
    except FileNotFoundError:
        raise SpaceEnvironmentError(
            f"gravity catalogue has no field {field_id!r} (known: {catalog_field_ids()})") from None
    sidecar = directory.joinpath(field_id + ".gfc.json")
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SpaceEnvironmentError(f"gravity catalogue field {field_id!r}: sidecar is missing") from None
    digest = hashlib.sha256(raw).hexdigest()
    if digest != meta.get("sha256"):
        raise SpaceEnvironmentError(
            f"gravity catalogue field {field_id!r}: sha256 mismatch (file {digest[:16]}... vs "
            f"sidecar {str(meta.get('sha256'))[:16]}...) -- data file is truncated or tampered")
    if len(raw) != int(meta.get("bytes", -1)):
        raise SpaceEnvironmentError(f"gravity catalogue field {field_id!r}: byte count mismatch")
    if not str(meta.get("license", "")).strip():
        raise SpaceEnvironmentError(
            f"gravity catalogue field {field_id!r}: sidecar states no license -- a bundled "
            "coefficient table must say under what terms it ships")
    field = _field_from_text(raw.decode("utf-8", errors="replace"), field_id + ".gfc", name=field_id)
    provenance = (f"{meta.get('citation', '')} | source: {meta.get('source_url', '')} | "
                  f"retrieved {meta.get('retrieved_utc', '')} | license: {meta['license']} | "
                  f"sha256 {digest}")
    body = str(meta.get("body", field.body)).lower()
    return GravityField(name=field.name, body=body, gm_m3_s2=field.gm_m3_s2, radius_m=field.radius_m,
                        n_max=field.n_max, tide_system=field.tide_system, citation=field.citation,
                        c_nm=field.c_nm, s_nm=field.s_nm, source=provenance,
                        retrieved_utc=str(meta.get("retrieved_utc", "")))
