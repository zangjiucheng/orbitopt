"""Shared pytest wiring for the CUDA (``gpu``-marked) tests.

Tests that need a real CuPy + CUDA device carry ``@pytest.mark.gpu``.

* Default (CPU CI, laptops without CUDA): ``gpu`` tests are *skipped* when
  ``orbitopt.core.gpu.GPU_AVAILABLE`` is false.
* ``ORBITOPT_REQUIRE_GPU=1`` (the GPU CI job, ``.github/workflows/gpu.yml``):
  a missing CUDA device is a hard error instead of a silent skip, so a
  misconfigured GPU runner can never report a green run that executed zero
  CUDA tests.
"""
from __future__ import annotations

import os
import sys

import pytest

REQUIRE_GPU = os.environ.get("ORBITOPT_REQUIRE_GPU", "0") == "1"

# No network from the test suite: the Mission Control window would otherwise
# stream Earth imagery tiles (viz.earth_tiles) whenever a test's camera is
# near Earth. Tests of the tile code pass their own fetcher.
os.environ["ORBITOPT_EARTH_TILES"] = "off"


@pytest.fixture(autouse=True)
def _no_modal_dialog_left_open():
    """A modal dialog left open blocks mouse input to every later window, so a
    later Qt test fails far from the cause (CI run 46756279050: a splitter drag
    that did nothing). Close it and fail the test that left it."""
    yield
    widgets = sys.modules.get("PySide6.QtWidgets")   # never import Qt for a test that did not
    app = widgets.QApplication.instance() if widgets else None
    if not hasattr(app, "activeModalWidget"):
        return
    left_open = []
    while (modal := app.activeModalWidget()) is not None and len(left_open) < 10:
        left_open.append(modal.windowTitle() or type(modal).__name__)
        modal.close()
    if left_open:
        pytest.fail(f"modal dialog(s) left open: {left_open}")


@pytest.hookimpl(trylast=True)
def pytest_runtest_logfinish(nodeid, location):
    """Run the deletions that a test left to Qt's event loop. The next nested loop would run them otherwise, and a
    broken one then crashes a test hundreds of tests away from the cause (CI run 51518174992)."""
    core = sys.modules.get("PySide6.QtCore")
    if core and core.QCoreApplication.instance():
        core.QCoreApplication.sendPostedEvents(None, core.QEvent.Type.DeferredDelete.value)


def _gpu_available() -> bool:
    from orbitopt.core.gpu import GPU_AVAILABLE

    return GPU_AVAILABLE


def pytest_sessionstart(session):
    if REQUIRE_GPU and not _gpu_available():
        raise pytest.UsageError(
            "ORBITOPT_REQUIRE_GPU=1 but no CuPy/CUDA device is usable "
            "(is cupy installed, the driver loaded, ORBITOPT_FORCE_CPU unset?)"
        )


def pytest_collection_modifyitems(config, items):
    if _gpu_available():
        return
    skip_gpu = pytest.mark.skip(reason="needs CuPy + a CUDA device (run in the GPU CI job)")
    for item in items:
        if item.get_closest_marker("gpu") is not None:
            item.add_marker(skip_gpu)
