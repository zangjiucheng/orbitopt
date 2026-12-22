"""Internal builder helpers over orbitopt's public scene file format
(orbitopt.scenes.scene_format / orbitopt/schemas/scene-1.0.json). Every
orbitopt.viz.* exporter (solar_system.py, mission_timeline.py,
geo_raising.py, and any future one) builds its output through
``body_entry``/``scene_document`` so every exporter produces the exact same
document shape -- the distinction between a static heliocentric snapshot and
a scrubbable mission timeline is just whether ``timeline``/``trail`` fields
are present, not a different document format.

This module is orbitopt's own *producer* convenience layer; it is not the
format's definition. The format itself -- what makes a document valid, and
what stays stable release to release -- lives in orbitopt.scenes.scene_format and
the JSON Schema it validates against, independent of whatever helpers this
module happens to offer. ``scene_document()`` stamps every document with the
current ``schemaVersion`` and validates it before returning, so a bug that
drifts one of orbitopt's own exporters out of sync with the published schema
fails immediately here, not silently in some downstream reader.

Colors are the same validated-categorical set used across every orbitopt
visualization (see the project README's dataviz notes): run
dataviz's scripts/validate_palette.js against any change here.
"""
from __future__ import annotations

from orbitopt.scenes.scene_format import SCHEMA_VERSION, validate_scene

COLOR = {
    "sun": "#fff4d6",
    "mercury": "#c4785a",
    "venus": "#ae8819",
    "earth": "#4c8eff",
    "mars": "#e14b3d",
    "jupiter": "#d9722e",
    "saturn": "#2fa97a",
    "uranus": "#2fa69e",
    "neptune": "#8c7fe0",
    "pluto": "#8c8496",
    "moon": "#928da3",
    "spacecraft": "#ffffff",
}

RADIUS_DISPLAY = {
    "sun": 10.0,
    "mercury": 3.2, "venus": 4.4, "earth": 4.6, "mars": 3.6,
    "jupiter": 7.4, "saturn": 6.8, "uranus": 5.4, "neptune": 5.3, "pluto": 2.6,
    "moon": 3.4, "spacecraft": 3.0,
}

# Packaged texture filenames (see orbitopt/viz/assets/textures/, and
# scene_renderer._load_texture which resolves these) -- 2K equirectangular
# JPGs sourced from Solar System Scope (solarsystemscope.com/textures,
# themselves based on NASA imagery/elevation data), CC BY 4.0. No entry for
# pluto or spacecraft: pluto has no readily available free texture of this
# kind, and spacecraft is a synthetic marker with no real imagery to show --
# both fall back to the renderer's point-marker rendering, same as any body
# with no `texture` at all.
TEXTURE = {
    "sun": "sun.jpg",
    "mercury": "mercury.jpg",
    "venus": "venus_surface.jpg",
    "earth": "earth_daymap.jpg",
    "mars": "mars.jpg",
    "jupiter": "jupiter.jpg",
    "saturn": "saturn.jpg",
    "uranus": "uranus.jpg",
    "neptune": "neptune.jpg",
    "moon": "moon.jpg",
}

# Real sidereal rotation period (hours) -- one full 360-degree spin relative
# to the stars, not the (longer, for a prograde rotator) solar day. Negative
# = retrograde (spins backward relative to its orbit -- Venus and Uranus are
# the two real ones here; Uranus is additionally tipped ~98 degrees on its
# side, not modelled by this single scalar). The Sun's is its equatorial
# rate (it doesn't rotate as a rigid body -- differential rotation makes any
# single number a simplification, equatorial is the conventional one to
# quote). The Moon's equals its own orbital period around Earth (tidal
# locking -- same face always points at Earth), not an independent value.
ROTATION_PERIOD_HOURS = {
    "sun": 587.28,
    "mercury": 1407.6,
    "venus": -5832.6,
    "earth": 23.9345,
    "mars": 24.6229,
    "jupiter": 9.9250,
    "saturn": 10.656,
    "uranus": -17.24,
    "neptune": 16.11,
    "moon": 655.728,
}


def earth_texture_mesh_azimuth_deg(longitude_deg: float) -> float:
    """The azimuth (degrees, measured counterclockwise about local +Z from
    local +X -- the same convention SceneRenderer's Z-axis-only rotation
    uses, see _apply_rotation_for_time/advance_rotation) that
    scene_renderer._equirectangular_sphere's UV mapping places real
    ``longitude_deg`` at, on the UNROTATED mesh (before any actor.orientation
    is applied). By that mapping's construction (u = azimuth / 2pi, texture
    longitude = u*360 - 180): local -X (azimuth 180) is real longitude 0
    (Greenwich), and azimuth increases with INCREASING EAST longitude -- the
    same right-handed sense as Earth's real rotation about +Z, so the whole
    map (not just Greenwich) lands non-mirrored once phase-aligned. Verified
    by render: with the geo_raising phase offset applied, Cape Canaveral's
    real ECLIPJ2000 direction looks straight at Florida.

    Lets a scene producer compute a ``rotation_phase_offset_deg`` (see
    ``body_entry``) that aligns a textured body's rendered orientation with
    a real epoch, given that epoch's real body-fixed-to-inertial rotation
    (e.g. ``orbitopt.bodies.earth_body_fixed_to_eclipj2000``) -- see
    ``viz/geo_raising.py``'s launch-site orientation fix for a worked
    example. Pure math, no epoch/frame dependency itself, so it stays in
    this compute-stack-free module rather than ``orbitopt.bodies``.
    """
    return (longitude_deg + 180.0) % 360.0


# Polar flattening f = (a - c) / a of bodies drawn as real spheres. Earth's is
# the WGS-84 value: its polar radius is 21 km shorter than the equatorial one,
# so a perfect sphere of the equatorial radius put the ground at mid latitudes
# ~4 km (at Starbase, 26 N) to ~21 km (poles) *above* the true surface --
# anything near the ground (a landing, a launch site) was drawn inside it.
FLATTENING = {
    "earth": 1.0 / 298.257223563,  # WGS-84 (NGA TR8350.2)
}


def body_entry(
    body_id,
    name,
    color,
    kind,
    radius_display=4.0,
    orbit=None,
    orbit_dashed=False,
    position=None,
    trail=None,
    info=None,
    texture=None,
    radius=None,
    rotation_period_hours=None,
    rotation_phase_offset_deg=None,
    orientation_basis=None,
    radius_exaggeration=None,
    flattening=None,
):
    """One entry in SceneData.bodies. ``orbit``/``position``/``trail`` are
    all optional and independent: a static planet has orbit+position, a
    time-animated spacecraft has trail (and usually no fixed position), a
    fixed reference body like the Sun or Earth-as-frame-origin has just
    position=[0,0,0].

    ``texture``/``radius`` are also optional and independent of the above --
    they ask the renderer for a real textured 3D sphere (see
    orbitopt.viz.scene_renderer) instead of the default point marker;
    passing only one of the two still renders as a point marker (see the
    schema's own description of these fields for why).

    ``rotation_period_hours`` only has a visible effect together with
    texture/radius (there's no marker-rendering equivalent of "spin") --
    see ROTATION_PERIOD_HOURS and scene_renderer.SceneRenderer.advance_rotation
    (timeline-less scenes) / SceneRenderer._apply_rotation_for_time (scenes
    with a timeline).

    ``rotation_phase_offset_deg`` is a static additional rotation (degrees,
    same Z-axis convention as the animated spin) added on top of whatever
    the animated angle already is -- with no offset (the default), a body's
    rendered orientation at t=0 is just whatever the untouched mesh's
    default orientation happens to be, unrelated to reality. Set this (see
    earth_texture_mesh_azimuth_deg) to align a body's rendered surface with
    its real orientation at the scene's reference epoch, e.g. so a real
    launch site actually appears under a trajectory that starts there. Made
    redundant by ``orientation_basis`` (which pins the FULL orientation, not
    just the spin phase); kept for bodies/scenes that don't supply one.

    ``orientation_basis`` is the body's real inertial orientation at timeline
    t=0 as a 3x3 row-major matrix (IAU body-fixed -> the scene's ECLIPJ2000
    frame, e.g. from bodies.body_fixed_to_eclipj2000_matrix): its third column
    is the real spin axis (north pole), so the renderer can tilt the body to its
    real obliquity AND spin it about that real axis, not the scene's +Z. This
    is what makes, e.g., the rendered Earth's equator line up with a
    geostationary ring built on the real equator. Supersedes
    rotation_phase_offset_deg when present; the pole/tilt it encodes is
    physical for every body, the absolute prime-meridian phase only where the
    texture is registered to the IAU frame (see
    bodies.body_fixed_to_eclipj2000_matrix).

    ``flattening`` (default: FLATTENING by ``body_id`` for a textured body)
    draws the sphere as an oblate ellipsoid about its pole.

    ``radius_exaggeration`` declares that ``radius`` is drawn this many times
    larger than the physical radius, so a viewer can label sizes as not to
    scale (see the schema's ``radiusExaggeration``).
    """
    entry = {"id": body_id, "name": name, "color": color, "kind": kind, "radiusDisplay": radius_display}
    if orbit is not None:
        entry["orbit"] = orbit
    if orbit_dashed:
        entry["orbitDashed"] = True
    if position is not None:
        entry["position"] = position
    if trail is not None:
        entry["trail"] = trail
    if info is not None:
        entry["info"] = info
    if texture is not None:
        entry["texture"] = texture
    if radius is not None:
        entry["radius"] = radius
    if rotation_period_hours is not None:
        entry["rotationPeriodHours"] = rotation_period_hours
    if rotation_phase_offset_deg is not None:
        entry["rotationPhaseOffsetDeg"] = rotation_phase_offset_deg
    if orientation_basis is not None:
        entry["orientationBasis"] = orientation_basis
    if radius_exaggeration is not None:
        entry["radiusExaggeration"] = radius_exaggeration
    # A textured body's flattening defaults from FLATTENING by id, so every
    # exporter's Earth is the same ellipsoid without each passing it.
    if flattening is None and texture is not None:
        flattening = FLATTENING.get(body_id)
    if flattening:
        entry["flattening"] = flattening
    return entry


def phase_spans(spans, min_length=1e-6) -> list:
    """Timeline ``phases`` from ``[(label, start, end), ...]`` or
    ``[(label, start, end, note), ...]`` in timeline units, in order. Spans
    shorter than ``min_length`` (e.g. a parking orbit of zero length when
    the trajectory starts at the burn) are dropped rather than drawn as
    slivers."""
    phases = []
    for span in spans:
        label, start, end = span[0], float(span[1]), float(span[2])
        if end - start < min_length:
            continue
        phase = {"label": label, "start": round(start, 6), "end": round(end, 6)}
        if len(span) > 3 and span[3]:
            phase["note"] = span[3]
        phases.append(phase)
    return phases


def crossing_times(times, distances, radius):
    """``(first_inside, last_inside)`` times at which ``distances`` (same
    length as ``times``) drops below / rises back above ``radius``, linearly
    interpolated between samples; ``None`` if it never goes inside."""
    import numpy as np

    t = np.asarray(times, dtype=float)
    d = np.asarray(distances, dtype=float)
    inside = np.flatnonzero(d < radius)
    if inside.size == 0:
        return None

    def cross(i0, i1):
        if d[i1] == d[i0]:
            return float(t[i1])
        f = (radius - d[i0]) / (d[i1] - d[i0])
        return float(t[i0] + f * (t[i1] - t[i0]))

    first, last = int(inside[0]), int(inside[-1])
    t_in = float(t[0]) if first == 0 else cross(first - 1, first)
    t_out = float(t[-1]) if last == len(t) - 1 else cross(last, last + 1)
    return t_in, t_out


def thin_trail_indices(times, max_points, keep=()):
    """Sorted indices of ``times`` to export when thinning a trail to about
    ``max_points`` samples, evenly spaced by index -- but never dropping a
    sample a viewer needs to place the body correctly:

    * the first and last samples;
    * every sample that shares its time with a neighbour. That is how a
      trail marks an impulsive maneuver: the pre-burn and the post-burn
      state at the same instant (same position, different velocity). The
      pair is an interpolation-segment break -- the renderer's Hermite
      never spans it (see scene_renderer._sample_trail) -- so dropping
      either half would splice the burn's velocity jump into a smooth
      cubic and misplace the body around the burn;
    * any explicit ``keep`` indices (e.g. a perilune or periapsis sample).

    The protected samples come on top of ``max_points``, so the result can
    be slightly longer than ``max_points``.
    """
    import numpy as np

    t = np.asarray(times, dtype=float)
    n = len(t)
    if n <= max_points:
        return np.arange(n)
    even = np.linspace(0, n - 1, max(int(max_points), 2)).round().astype(int)
    same = np.flatnonzero(np.diff(t) == 0.0)
    protected = np.concatenate([same, same + 1, np.asarray(list(keep), dtype=int)])
    return np.unique(np.concatenate([even, protected, [0, n - 1]]))


def scene_document(scene_id, title, bodies, distance_unit="AU", subtitle=None, central_body_id=None, timeline=None):
    doc = {
        "schemaVersion": SCHEMA_VERSION,
        "id": scene_id,
        "title": title,
        "distanceUnit": distance_unit,
        "bodies": bodies,
    }
    if subtitle is not None:
        doc["subtitle"] = subtitle
    if central_body_id is not None:
        doc["centralBodyId"] = central_body_id
    if timeline is not None:
        doc["timeline"] = timeline
    validate_scene(doc)  # every orbitopt exporter stays honest against the published schema
    return doc
