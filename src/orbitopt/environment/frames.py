"""Frame requirements of the space-environment contract (E20-01).

Force laws are frame statements: ``a = f(r, v, t)`` means nothing unless the
frame of ``(r, v)`` is fixed, because a drag law's velocity is *relative to
the co-rotating atmosphere* and a rotating-frame ``v`` carries the ground
speed. The contract therefore borrows the one frame vocabulary of the
package (Flight Lab v1 via :func:`orbitopt.mission.contract`'s re-export of
``FRAMES``: ``GCRS`` / ``ECEF`` / ``LAUNCH_ECI``) rather than minting a
second dialect, and every force model declares the single frame its inputs
are expressed in. A stack refuses members whose frames disagree, and a
sample whose frame is not the stack's is rejected before any model is
evaluated -- converting is the frame bridge's job
(:mod:`orbitopt.flightlab.frames`), never a force model's.

Only inertial members of the vocabulary can carry a force model: ``ECEF`` is
rotating, and a perturbation acceleration written in it silently misses the
Coriolis and centrifugal terms, so the contract rejects it fail-closed.
"""
from __future__ import annotations

from .errors import FrameContractError
from orbitopt.flightlab.contract import FRAMES

#: The package's one frame vocabulary (Flight Lab v1), re-exported so
#: :mod:`orbitopt.environment` consumers need not know where it lives.
MISSION_FRAMES = FRAMES

#: Which vocabulary members are inertial enough to state a force law in.
#: ``ECEF`` is excluded on purpose -- see the module docstring.
INERTIAL_FRAMES = ("GCRS", "LAUNCH_ECI")


def require_inertial_frame(frame: object, where: str) -> str:
    """The frame, validated to be an inertial member of the vocabulary;
    raises :class:`~orbitopt.environment.errors.FrameContractError`
    otherwise (fail-closed: unknown strings are rejected, not guessed)."""
    if frame not in MISSION_FRAMES:
        raise FrameContractError(
            f"{where}: frame {frame!r} is not one of the package's contract frames {MISSION_FRAMES}")
    if frame not in INERTIAL_FRAMES:
        raise FrameContractError(
            f"{where}: frame {frame!r} is rotating; force models must be stated in an inertial "
            f"frame {INERTIAL_FRAMES} (convert first via orbitopt.flightlab.frames)")
    return str(frame)
