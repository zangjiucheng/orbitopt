"""Spherical harmonic gravity models (E20-02).

The pieces: :mod:`.legendre` (normalized associated Legendre recursions),
:mod:`.coefficients` (ICGEM ``.gfc`` loader + verified catalogue),
:mod:`.model` (the :class:`~.model.SphericalHarmonicGravityModel` force
model, GCRS-stated with analytical partials). The catalogue files under
``orbitopt/data/gravity/`` ship with ``.gfc.json`` provenance sidecars;
:func:`load_catalog_field` refuses to return a field whose digest does
not match its sidecar.
"""
from __future__ import annotations

from .coefficients import GravityField, catalog_field_ids, load_catalog_field, load_gfc
from .legendre import alf_table
from .model import SphericalHarmonicGravityModel, body_fixed_rotation, prime_meridian_rad

#: The one gravity field the default registry ships with (task AC: registered
#: builtin with provenance); lunar/planetary fields stay pluggable loads.
BUILTIN_EARTH_GRAVITY_FIELD_ID = "EGM2008_70"
BUILTIN_EARTH_GRAVITY_MODEL_ID = "earth-gravity-egm2008-70"


def builtin_earth_gravity_model() -> SphericalHarmonicGravityModel:
    return SphericalHarmonicGravityModel(field=load_catalog_field(BUILTIN_EARTH_GRAVITY_FIELD_ID),
                                         field_id=BUILTIN_EARTH_GRAVITY_FIELD_ID,
                                         model_id=BUILTIN_EARTH_GRAVITY_MODEL_ID)


__all__ = ["GravityField", "SphericalHarmonicGravityModel", "alf_table", "body_fixed_rotation",
           "catalog_field_ids",
           "load_catalog_field", "load_gfc", "prime_meridian_rad",
           "builtin_earth_gravity_model", "BUILTIN_EARTH_GRAVITY_FIELD_ID",
           "BUILTIN_EARTH_GRAVITY_MODEL_ID"]
