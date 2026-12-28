"""Mission Control: a persistent, general-purpose desktop app for browsing
every scene this framework can produce (solar system, the Artemis II
mission, and any future one -- or any scene JSON someone hands it via
File > Open) -- not a script that renders one scene and exits. Built with
PySide6 + pyvistaqt: the 3D content is the same PyVista/VTK renderer as
pv_viewer.py (see scene_renderer.py, shared by both), the surrounding
chrome (mission list, orbit-info cards, time-warp strip) is real Qt
widgets styled after a dark "tracking station" look (theme.py) -- KSP's
map view was the reference point for what that chrome should *do*
(a vessel/mission list you switch between, a time-warp control strip, a
per-body info readout), not a literal skin to imitate.

Layout of the package:

* state.py        -- MissionState: the loaded scene, current time and body
                     selection, shared by every panel through Qt signals.
* sidebar.py      -- the mission list (left).
* candidate_panel.py -- the optimizer's candidate trajectories (left).
* inspector.py    -- measure readout, maneuver list and body cards (right).
* timeline_bar.py -- play / time-warp / event scrubber (bottom).
* view_strip.py   -- which body the view is centered on, and body scale.
* verification_panel.py -- the scene's verification reports (right, 2nd tab).
* charts.py       -- linked 2D charts under the 3D view (porkchop, distance).
* viewport.py     -- the embedded VTK view; compute.py -- background loads.

This module only assembles those pieces and owns what is specific to the
3D view: camera presets, tracking/face-lock/focus, viewport picking, the
maneuver arrow, and the playback timer.

Run: orbitopt  (or orbitopt-app / python -m orbitopt); main() is the entry point.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtCore import QSize, Qt, QThread, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt import records
from orbitopt.scenes.missions import high_fidelity_loader, list_missions, verification_off_note
from orbitopt.viz import icons
from orbitopt.viz.candidate_panel import CandidatePanel
from orbitopt.viz.charts import ChartPanel
from orbitopt.viz.flight_labels import label_text, labelled_bodies
from orbitopt.viz.compute import BackendProbeWorker, ComputePool, SceneLoader
from orbitopt.viz.source_watch import SourceWatch
from orbitopt.viz.icon import app_icon, set_macos_dock_icon
from orbitopt.viz.inspector import InspectorPanel
from orbitopt.viz.preferences import PreferencesDialog, preferences_shortcuts
from orbitopt.viz.research.page import ResearchPage
from orbitopt.viz.sidebar import MissionSidebar
from orbitopt.viz.tutorials import BUILDERS as TUTORIAL_BUILDERS, TUTORIAL_CATALOG, TutorialBanner
from orbitopt.viz.workspace_nav import (
    COMPARE,
    ENVIRONMENTS,
    HOME,
    MISSIONS,
    MULTIBODY,
    OPTIMIZE,
    PARENT,
    RUNS,
    VEHICLES,
    CommandPalette,
    PaletteItem,
    WorkspaceBar,
)
from orbitopt.viz.state import (
    MissionState,
    adjacent_event,
    altitude_reference,
    eased_speed,
    maneuver_windows,
    nearest_maneuver,
    timeline_span,
)
from orbitopt.viz.theme import BG_VOID, DANGER, HAIRLINE, INK_MUTED, SUCCESS, stylesheet
from orbitopt.viz.timeline_bar import TimelineBar, timeline_unit_seconds
from orbitopt.viz.ui_kit import MetricRow, StatusBadge
from orbitopt.viz.verification_panel import (
    VerificationPanel,
    display_subtitle,
    selection_badge_state,
    verification_badge_state,
)
from orbitopt.viz.view_strip import ViewStrip
from orbitopt.viz.widgets import SpinnerWidget, ViewControlsPopover

# Minimum spacing between two timeline-scrub scene refreshes (~60 Hz). A
# slider drag emits valueChanged once per mouse-move event -- often several
# hundred Hz on a high-rate mouse -- and every extra refresh beyond what the
# display can show is pure CPU/GPU cost that made fast scrubbing stutter.
SCRUB_MIN_INTERVAL_MS = 16.0

WEBSITE_URL = "https://zangjiucheng.github.io/orbitopt/"
REPOSITORY_URL = "https://github.com/zangjiucheng/orbitopt"
FLIGHTLAB_SIDEBAR_LABEL = "Flight Lab"
FLIGHTLAB_COMPARE_SUBTITLE = "Two runs side by side: inputs, outcomes and why they differ"
#: Loader-key prefix of a Flight Lab run (the rest is the run directory).
FLIGHT_RUN_KEY_PREFIX = "flightrun:"

# Auto-slow near a timeline event (TLI burn, closest approach, entry interface,
# ...) so fast-forwarding through a mission doesn't blow past the moments that
# actually matter -- the window is a *fraction* of the mission's own timeline
# span (the same 5% that caps each burn's arrow window, see state.maneuver_windows),
# not a fixed day count, since a short and a long mission should each get a
# proportionally-sized "slow down here" zone. Playback eases toward
# EVENT_SLOWDOWN_TARGET_WARP, an absolute warp (simulated seconds per real
# second), not a ratio of the chosen warp -- see state.eased_speed for why.
# 1,000x is the KSP level closest to the old 0.02 day/s (1,728x).
EVENT_SLOWDOWN_WINDOW_FRACTION = 0.05
EVENT_SLOWDOWN_TARGET_WARP = 1_000.0

# Axial rotation is ambient motion for a scene with no timeline of its own
# (the Solar System view) -- driven by this continuous wall-clock timer (see
# SceneRenderer.advance_rotation), since there's no mission "current time"
# for it to track otherwise. A scene *with* a timeline (a mission) instead
# gets its rotation driven exactly by the mission's own current time (see
# SceneRenderer._apply_rotation_for_time, called from set_time()), so it
# stays in lockstep with scrubbing/pausing/time-warp speed instead of this
# constant rate; this timer's ticks are then a no-op for such a scene (see
# advance_rotation). 1 simulated hour per real second is a chosen, clearly-
# labelled acceleration (real-time rotation would be imperceptibly slow
# over a normal viewing session): Earth completes a visible spin in ~24s,
# Jupiter (fastest real rotator, ~10h) in ~10s, Venus/the Moon (both
# 500-6000h) stay visually still, same as they really would.
ROTATION_SIM_HOURS_PER_REAL_SECOND = 1.0

# Clicking a maneuver row auto-frames its burn: the camera zooms in on the
# spacecraft at the burn instant, to an ABSOLUTE distance of this multiple of
# the scene's maneuver-arrow length (_maneuver_base_len, itself a fraction of
# the orbit radius -- so the burn scale, shared by every event). Absolute, not
# a relative dolly-in, so repeated clicks land on the same framing instead of
# compounding. At 3x, the (camera-distance-clamped) arrow fills roughly half
# the view with the spacecraft centered -- close enough to read the maneuver,
# wide enough to keep some orbit context. Falls back to zoom_to_body's default
# relative zoom for a scene whose events carry no burn vectors.
EVENT_ZOOM_ARROW_MULTIPLE = 3.0


def _flown_vehicle(run_dir: Path) -> str | None:
    """The digest of the vehicle file that a run flew."""
    try:
        return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")).get("vehicle_sha256")
    except (OSError, ValueError):
        return None


def _norm3(v) -> float:
    return (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5


class MissionControlWindow(QMainWindow):
    def __init__(self, *, initial_workspace: str = HOME):
        super().__init__()
        self.setWindowTitle("Mission Control — orbitopt")
        self.setWindowIcon(app_icon())
        self._size_to_screen()
        self.setStyleSheet(stylesheet())

        # The scene, current time and body selection live here; every panel
        # subscribes to its signals (see state.py).
        self.state = MissionState(self)

        self._scene_cache: dict[str, dict] = {}
        # Sidebar key -> registry mission id (built-ins/plugins only; File >
        # Open scenes have none), the active key, and the keys whose loader
        # was switched to its high-fidelity-verification variant.
        self._mission_ids: dict[str, str] = {}
        self._active_key: str | None = None
        self._active_label: str | None = None
        # Flight Lab is a second list in the same window: a run loads like a
        # mission (same view, timeline, inspector). Each list remembers its
        # last pick so switching modes brings it back.
        self._flightlab_active = False
        self._mission_active: tuple[str | None, str | None] = (None, None)
        self._flight_active: tuple[str | None, str | None] = (None, None)
        #: flight-run key -> (bundle, target, telemetry channels, manifest mtime)
        self._flight_data: dict[str, tuple] = {}
        self._compare_shown = False
        self._verified_keys: set[str] = set()
        self._loaders: dict[str, callable] = {}
        self._playing = False
        self._play_direction = 1  # +1 forward, -1 backwards

        self._loading = False
        self._compute_pool = ComputePool()
        # closeEvent terminates the worker, but an app.quit() that never closes
        # this window (or a window that was never shown) would not; then
        # concurrent.futures' exit hook joins the executor and waits out a
        # possibly minutes-long compute. aboutToQuit covers that path.
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._compute_pool.terminate)
        self._load_thread: QThread | None = None
        self._load_worker: SceneLoader | None = None
        self._load_start_ts: float = 0.0
        self._backend_probe_thread: QThread | None = None
        self._backend_probe_worker: BackendProbeWorker | None = None
        self._backend_probed = False
        self._closing = False

        # 3D viewport is constructed lazily on first 3D workspace entry so
        # launching into Research (or pure-Qt Optimize/Vehicles)
        # never imports PyVista/VTK or initializes an OpenGL context.
        self._plotter = None
        self._renderer = None

        # 3D-view-only state (camera behavior, not mission data).
        self._viewport_press_pos: tuple[int, int] | None = None
        self._tracking = False
        self._lock_reference_body_id: str | None = None
        self._view_axis: str | None = None
        self._view_negative = False
        self._focus_zoomed = False
        self._pre_focus_camera: tuple | None = None
        self._maneuver_base_len = 0.0
        self._maneuver_max_dv = 1.0
        self._maneuver_windows: dict[int, float] = {}

        self._timer = QTimer(self)
        # ~60 fps playback. It was 33 ms (30 fps) while each tick drew the
        # view 3-4 times; with renders coalesced (viewport.render) a tick
        # costs well under a frame. A PreciseTimer: the default coarse timer
        # may fire up to 5% late, which shows as uneven frame pacing.
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)
        self._last_tick_ms = None
        # Set only while _on_tick is moving time, so _on_time_changed knows to
        # refresh immediately (with this dt for camera-tracking smoothing)
        # instead of going through the scrub throttle.
        self._tick_dt: float | None = None

        # Scrub render throttle (see _on_time_changed): a drag can move time
        # far faster than the screen refreshes, so at most one scene
        # refresh+render runs per SCRUB_MIN_INTERVAL_MS; anything in between
        # is coalesced into one trailing refresh at the latest time.
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.timeout.connect(self._apply_scrub)
        self._last_scrub_render_ms = float("-inf")

        # Started lazily once a 3D viewport is initialized and paused while on
        # the Research page so it uses zero 3D render ticks.
        self._rotation_timer = QTimer(self)
        self._rotation_timer.setInterval(33)
        self._rotation_timer.timeout.connect(self._on_rotation_tick)
        self._last_rotation_tick_ms = None

        self._build_ui()
        self.state.time_changed.connect(self._on_time_changed)

        # Streamed Earth imagery: re-pick tiles for the camera and show the
        # ones that finished downloading. Started lazily with the 3D viewport.
        self._tile_timer = QTimer(self)
        self._tile_timer.setInterval(200)
        self._tile_timer.timeout.connect(self._on_tile_tick)

        # Hot reload: missions are computed by a worker process that imported
        # the code once, so an edited source file changes nothing until that
        # worker is replaced. Poll for edits once 3D services start.
        self._source_watch = SourceWatch()
        self._source_changed = False
        self._source_changed_files: tuple[str, ...] = ()
        self._source_change_text = ""
        self._restart_pending = False   # set by _restart_app; closeEvent re-execs main() after teardown
        # Sidebar keys whose scene is a shipped precomputed one made by older
        # code (scene_cache.SHIPPED_STALE_KEY): the same button offers to
        # recompute them.
        self._stale_keys: set[str] = set()
        self._source_timer = QTimer(self)
        self._source_timer.setInterval(1500)
        self._source_timer.timeout.connect(self._check_source)
        self.state.selection_changed.connect(self._update_measure)
        self.state.frame_changed.connect(self._on_frame_changed)
        self.state.candidate_changed.connect(self._on_candidate_changed)
        self._populate_builtin_missions(auto_select=False)
        if initial_workspace == HOME:
            self._show_home()
        else:
            self._root_stack.setCurrentWidget(self.splitter)
            if initial_workspace == MISSIONS:
                self._ensure_viewport()
                if self.sidebar.count():
                    self.sidebar.select_row(0)
            else:
                self._on_workspace(initial_workspace)

    @property
    def plotter(self):
        """The embedded PyVista/VTK interactor, constructed on first use."""
        self._ensure_viewport()
        return self._plotter

    @property
    def renderer(self):
        """The shared SceneRenderer, constructed alongside the viewport."""
        self._ensure_viewport()
        return self._renderer

    @property
    def viewport_ready(self) -> bool:
        """Whether the 3D PyVista/VTK viewport has been initialized yet."""
        return self._plotter is not None

    def _ensure_3d_services(self) -> None:
        """Start the background source watcher and one-time GPU probe once 3D is used."""
        if not self._source_timer.isActive():
            self._source_timer.start()
        if not self._backend_probed:
            self._backend_probed = True
            self._start_backend_probe()

    def _ensure_viewport(self) -> None:
        """Lazily import PyVista/VTK and mount the 3D interactor on first 3D visit."""
        if self._plotter is not None:
            return
        from orbitopt.viz.scene_renderer import SceneRenderer
        from orbitopt.viz.viewport import DebouncedInteractor

        self._plotter = DebouncedInteractor(self._viewport_host)
        self._plotter.set_background(BG_VOID)
        self._plotter.enable_anti_aliasing()
        self._renderer = SceneRenderer(self._plotter)
        if hasattr(self, "imagery_action"):
            self._renderer.tiles.set_enabled(self.imagery_action.isChecked())
        self._viewport_host.layout().addWidget(self._plotter)
        self._install_viewport_picking()
        self._ensure_3d_services()
        if self._root_stack.currentWidget() is not self.research_page:
            self._rotation_timer.start()
            self._tile_timer.start()

    def _size_to_screen(self):
        """Open at a comfortable size that always fits the current display.

        The old hard-coded 1500x950 was taller than a laptop's usable height
        (menu bar + Dock eat into it), so the window opened partly off-screen.
        availableGeometry() already excludes the macOS menu bar and Dock, so
        clamping to a fraction of it -- and centering within it -- keeps the
        whole window on screen on any monitor while still preferring a roomy
        default on large ones.
        """
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            self.resize(1360, 820)
            return
        avail = screen.availableGeometry()
        width = min(1500, int(avail.width() * 0.9))
        height = min(900, int(avail.height() * 0.9))
        self.resize(width, height)
        self.move(
            avail.x() + (avail.width() - width) // 2,
            avail.y() + (avail.height() - height) // 2,
        )

    # ------------------------------------------------------------------ UI
    _RAIL_W = 30          # width of a collapsed panel's rail strip
    _LEFT_MIN = 170       # min drag width of the missions panel
    _RIGHT_MIN = 200      # min drag width of the body-info panel

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        # Research or one of the Advanced workspaces; Ctrl/Cmd+K jumps anywhere.
        # See workspace_nav.
        self.workspace_bar = WorkspaceBar()
        self.workspace_bar.home_requested.connect(self._show_home)
        self.workspace_bar.workspace_changed.connect(self._on_workspace)
        self.workspace_bar.palette_requested.connect(self._open_palette)
        self.workspace_bar.sidebar_toggle_requested.connect(self._toggle_sidebar)
        self.workspace_bar.inspector_toggle_requested.connect(self._toggle_info_panel)
        root.addWidget(self.workspace_bar)
        self.tutorial_banner = TutorialBanner(self)
        root.addWidget(self.tutorial_banner)
        self.palette = CommandPalette(self)
        self.tasks = CommandPalette(self)
        self.tasks.limit = records.MOST_FOLDERS
        self.tasks.query.setPlaceholderText("Filter tasks by name, status, type or folder…")
        self.tasks.empty_hint = "No tasks yet. Start a tour, orbit launch or method run in Research."
        self.workspace_bar.tasks_button.clicked.connect(self._open_tasks)

        # The home page: pure Qt, so nothing loads 3D/VTK before a workspace needs it.
        self.research_page = ResearchPage(others=self._folders_with_work)
        self.research_page.record_requested.connect(self._open_record_from_research)
        self.research_page.scene_requested.connect(self._open_from_research)
        self.research_page.flight_requested.connect(self._open_flight_from_research)
        self.research_page.compare_requested.connect(self._compare_from_research)
        self.research_page.vehicle_requested.connect(self._vehicle_beside_flight)
        self.research_page.mission_requested.connect(self._open_builtin_mission)
        self.research_page.folder_added.connect(lambda folder: self.flightlab_nav.add_root(folder, select=False))
        self.research_page.tutorial.form_requested.connect(
            lambda: self.tutorial_banner.active_id is not None and self.tutorial_banner.close_tutorial())
        self._research_flights: set[str] = set()
        self._research_scenes: dict[str, int] = {}  # path -> modification time of the version on screen

        # A splitter (not a fixed HBox) makes both side panels drag-resizable.
        # Each side is a QStackedWidget that flips between the full panel and a
        # thin rail carrying an expand button -- so the collapse/expand control
        # lives on the panel itself, and a collapsed panel still leaves a
        # handle to bring it back.
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setObjectName("mainSplitter")
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(4)

        self.sidebar = MissionSidebar()
        self.sidebar.mission_activated.connect(self._on_mission_activated)
        self.sidebar.open_file_clicked.connect(self._open_file)
        self.sidebar.collapse_clicked.connect(self._toggle_sidebar)
        self.candidate_panel = CandidatePanel(self.state)
        self.candidate_panel.show_all_box.toggled.connect(lambda _on: self._apply_candidate_highlight())
        self.sidebar.add_section(self.candidate_panel)
        for label in self.sidebar.findChildren(QLabel, "appTitle"):
            label.hide()   # the workspace bar carries the product mark
        self.left_rail = self._build_rail(icons.chevron_right_icon, self._toggle_sidebar, "Show the sidebar")
        self.left_stack = QStackedWidget()
        self.left_stack.addWidget(self.sidebar)
        self.left_stack.addWidget(self.left_rail)
        self.left_stack.setMinimumWidth(self._LEFT_MIN)
        self.splitter.addWidget(self.left_stack)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self._build_title_bar())
        self.view_strip = ViewStrip(self.state)
        center_layout.addWidget(self.view_strip)

        # Placeholder host for the 3D VTK viewport: DebouncedInteractor and
        # SceneRenderer are mounted inside on first 3D use (_ensure_viewport).
        self._viewport_host = QWidget(center)
        self._viewport_host.setStyleSheet(f"background: {BG_VOID};")
        viewport_layout = QVBoxLayout(self._viewport_host)
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        viewport_layout.setSpacing(0)

        # The 3D view and a loading page share one slot. We swap to the loading
        # page (rather than overlaying a Qt widget on top of the view) because
        # the embedded VTK surface is a native GL context Qt's compositor
        # doesn't reliably draw sibling widgets over -- the same reason
        # QWidget.grab() comes back black for it (see README). A QStackedWidget
        # swap composites cleanly.
        self.center_stack = QStackedWidget()
        self.center_stack.addWidget(self._viewport_host)
        self.center_stack.addWidget(self._build_loading_page())
        # Flight Lab: the sidebar's switch swaps the mission list for the
        # list of flight runs on disk; a run renders in this same view. Only
        # the run comparison is a page of its own.
        from orbitopt.flightlab.ui.compare_page import FlightLabComparePage
        from orbitopt.flightlab.ui.flight_panel import FlightRunPanel, TelemetryPanel
        from orbitopt.flightlab.ui.nav import FlightLabNav
        from orbitopt.flightlab.ui.vehicle_page import VehiclePage

        self.flightlab_nav = FlightLabNav()
        self.flightlab_nav.run_activated.connect(self._on_flight_run_activated)
        self.flightlab_nav.compare_clicked.connect(self._show_flight_compare)
        self.flightlab_nav.vehicle_activated.connect(self._show_vehicle)
        self.flightlab_nav.page_changed.connect(self._on_flight_nav_page)
        self.flightlab_compare = FlightLabComparePage()
        self._flightlab_index = self.center_stack.addWidget(self.flightlab_compare)
        # the read-only Vehicle page: the other Flight Lab view that is not the 3D scene
        self.vehicle_page = VehiclePage()
        self._vehicle_index = self.center_stack.addWidget(self.vehicle_page)
        # Optimize: natural language to a verified run. Built on first visit (see _show_optimize), so startup
        # imports nothing of orbitopt.agent and works without the agent extras.
        self.optimize_host = QWidget()
        QVBoxLayout(self.optimize_host).setContentsMargins(0, 0, 0, 0)
        self.optimize_workspace = None
        self._optimize_index = self.center_stack.addWidget(self.optimize_host)
        # Environment Comparison: the force-model stack workbench, also built on first visit.
        self.environment_host = QWidget()
        QVBoxLayout(self.environment_host).setContentsMargins(0, 0, 0, 0)
        self.environment_workspace = None
        self._environment_index = self.center_stack.addWidget(self.environment_host)
        # Multi-body Science Workspace: the CR3BP study workbench, built on first visit too.
        self.multibody_host = QWidget()
        QVBoxLayout(self.multibody_host).setContentsMargins(0, 0, 0, 0)
        self.multibody_workspace = None
        self._active_pages = ()
        self._task_count = 0
        self._task_items = []
        self.research_page.tasks_changed.connect(self._update_tasks)
        self._activity_timer = QTimer(self)
        self._activity_timer.timeout.connect(self._check_activity)
        self._activity_timer.start(1000)
        self._multibody_index = self.center_stack.addWidget(self.multibody_host)
        # QStackedWidget includes hidden pages in its minimum size. The
        # comparison page must not impose its height on the 3D workspace.
        pages = [self.center_stack.widget(i) for i in range(self.center_stack.count())]
        original_policies = [page.sizePolicy() for page in pages]

        def fit_current_page(index: int) -> None:
            for i, (page, original) in enumerate(zip(pages, original_policies)):
                policy = QSizePolicy(original)
                if i != index:
                    policy.setVerticalPolicy(QSizePolicy.Policy.Ignored)
                page.setSizePolicy(policy)

        self.center_stack.currentChanged.connect(fit_current_page)
        self.center_stack.currentChanged.connect(self._on_center_page)
        fit_current_page(self.center_stack.currentIndex())
        self._flight_page_index = self._flightlab_index   # which of the two is up
        self.sidebar.set_flightlab_panel(self.flightlab_nav)
        self.sidebar.mode_changed.connect(self._on_sidebar_mode)
        self.sidebar.mode_changed.connect(lambda _m: self._sync_workspace())
        self.flightlab_nav.page_changed.connect(lambda _p: self._sync_workspace())
        # the workspace bar replaces these switches; they remain as the code-level API
        for button in (*self.sidebar.mode_buttons.values(), *self.flightlab_nav.page_buttons.values(),
                       self.flightlab_nav.compare_button):
            button.hide()
        self.flight_panel = FlightRunPanel()
        self.flight_panel.time_requested.connect(self._seek_flight_time)
        self.telemetry_panel = TelemetryPanel()
        self.telemetry_panel.time_requested.connect(self._seek_flight_time)
        self.state.time_changed.connect(self._on_flight_time)

        # The 3D view over the linked 2D charts; the splitter lets the charts
        # be dragged smaller, never the 3D view away.
        self.chart_panel = ChartPanel(self.state)
        plot_controls = QWidget(self.chart_panel)
        plot_controls_layout = QHBoxLayout(plot_controls)
        plot_controls_layout.setContentsMargins(0, 0, 8, 0)
        plot_controls_layout.addWidget(self.telemetry_panel.plots_button)
        self.chart_panel.setCornerWidget(plot_controls, Qt.TopRightCorner)
        plot_controls.hide()
        self.chart_panel.currentChanged.connect(
            lambda _index: plot_controls.setVisible(
                self.chart_panel.currentWidget() is self.telemetry_panel))
        from orbitopt.viz.body_strip import BodyStrip
        self.body_strip = BodyStrip(self.state)
        self.body_strip.focus_requested.connect(self._focus_from_strip)
        self.plot_area = QWidget()
        plots = QVBoxLayout(self.plot_area)
        plots.setContentsMargins(0, 0, 0, 0)
        plots.setSpacing(0)
        plots.addWidget(self.body_strip)
        plots.addWidget(self.chart_panel, 1)
        self.center_splitter = QSplitter(Qt.Vertical)
        self.center_splitter.setObjectName("centerSplitter")
        self.center_splitter.setHandleWidth(14)
        self.center_splitter.setStyleSheet(
            f"QSplitter#centerSplitter::handle:vertical {{ background: {HAIRLINE}; }}"
            f"QSplitter#centerSplitter::handle:vertical:hover {{ background: {INK_MUTED}; }}"
        )
        self.center_splitter.addWidget(self.center_stack)
        self.center_splitter.addWidget(self.plot_area)
        self.center_splitter.setCollapsible(0, False)
        self.center_splitter.setCollapsible(1, False)
        plot_handle = self.center_splitter.handle(1)
        plot_handle.setToolTip("Drag up or down to resize the plots")
        grip_layout = QHBoxLayout(plot_handle)
        grip_layout.setContentsMargins(0, 0, 0, 0)
        grip = QFrame(plot_handle)
        grip.setFixedSize(36, 3)
        grip.setAttribute(Qt.WA_TransparentForMouseEvents)
        grip.setStyleSheet(f"background: {INK_MUTED}; border-radius: 1px;")
        grip_layout.addWidget(grip, 0, Qt.AlignCenter)
        self.center_splitter.setStretchFactor(0, 1)
        self.center_splitter.setStretchFactor(1, 1)
        self.center_splitter.setSizes([440, 250])
        center_layout.addWidget(self.center_splitter, stretch=1)

        self.timeline_bar = TimelineBar(self.state)
        self.timeline_bar.play_clicked.connect(lambda: self._toggle_play(+1))
        self.timeline_bar.reverse_clicked.connect(lambda: self._toggle_play(-1))
        self.timeline_bar.auto_slow_toggled.connect(self._on_auto_slow_toggled)
        self.timeline_bar.event_step_requested.connect(self._seek_relative_event)
        # Dragging the playhead pauses: playback kept moving it out from under
        # the pointer. It stays paused when the drag ends.
        self.timeline_bar.scrub_started.connect(lambda: self._playing and self._set_playing(False))
        center_layout.addWidget(self.timeline_bar)
        self.splitter.addWidget(center)

        self.inspector = InspectorPanel(self.state)
        self.inspector.body_clicked.connect(self._on_card_clicked)
        self.inspector.event_clicked.connect(self._seek_to_event)
        self.verification_panel = VerificationPanel(self.state)
        self.verification_panel.verify_requested.connect(self._run_high_fidelity_verification)
        # Inspector and Verification share the right column as tabs; the
        # collapse chevron moves to the tab bar's corner so it serves both.
        self.inspector.collapse_btn.hide()
        self.right_tabs = QTabWidget()
        self.right_tabs.setObjectName("rightTabs")
        self.right_tabs.setDocumentMode(True)
        # Without these the native tab-bar base paints a light strip past the
        # last tab, ignoring the dark stylesheet.
        self.right_tabs.tabBar().setDrawBase(False)
        self.right_tabs.setAttribute(Qt.WA_StyledBackground, True)
        self.right_tabs.addTab(self.inspector, "Inspector")
        self.right_tabs.addTab(self.verification_panel, "Verification")
        collapse = QPushButton()
        collapse.setObjectName("panelCollapse")
        collapse.setIcon(icons.chevron_right_icon())
        collapse.setIconSize(QSize(12, 12))
        collapse.setToolTip("Collapse the right panel")
        collapse.clicked.connect(self._toggle_info_panel)
        self.right_tabs.setCornerWidget(collapse, Qt.TopRightCorner)
        self.right_rail = self._build_rail(icons.chevron_left_icon, self._toggle_info_panel, "Show body info")
        self.right_stack = QStackedWidget()
        self.right_stack.addWidget(self.right_tabs)
        self.right_stack.addWidget(self.right_rail)
        self.right_stack.setMinimumWidth(self._RIGHT_MIN)
        self.splitter.addWidget(self.right_stack)

        # Only the center grows when the window resizes; the panels keep width.
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([220, 900, 260])
        self._left_w = 220
        self._right_w = 260

        self._root_stack = QStackedWidget()
        self._root_stack.addWidget(self.research_page)
        self._root_stack.addWidget(self.splitter)
        root.addWidget(self._root_stack, 1)
        # The two panel toggles live in the top bar now; the in-panel chevrons
        # and the collapsed rails' expand buttons would only duplicate them.
        self.sidebar.collapse_btn.hide()
        collapse.hide()
        for rail in (self.left_rail, self.right_rail):
            for button in rail.findChildren(QPushButton):
                button.hide()
        self.preferences = PreferencesDialog(self)   # one for the app; Optimize adds its Connection section
        self.research_page.script_page.chat.settings_button.clicked.connect(self._open_preferences)
        self.research_page.card.settings_button.clicked.connect(self._open_preferences)
        self._sync_research_connection()
        self._build_menu()
        from PySide6.QtGui import QKeySequence, QShortcut

        QShortcut(QKeySequence("Ctrl+K"), self, activated=self._open_palette)   # Cmd+K on macOS
        QShortcut(QKeySequence("Ctrl+0"), self, activated=self._show_home)      # Cmd+0 on macOS
        QShortcut(QKeySequence("Ctrl+B"), self, activated=self._toggle_sidebar)
        QShortcut(QKeySequence("Ctrl+Shift+B"), self, activated=self._toggle_info_panel)
        self.statusBar().showMessage("Ready")

    def _build_rail(self, icon_fn, handler, tip: str) -> QWidget:
        """A thin vertical strip shown when a panel is collapsed: just an expand
        button, so the panel can be summoned back from its own edge. ``icon_fn``
        is one of icons.py's chevron_*_icon functions, not a text glyph -- see
        icons.py's module docstring for why."""
        rail = QWidget()
        rail.setObjectName("railBar")
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(3, 9, 3, 9)
        layout.setSpacing(0)
        btn = QPushButton()
        btn.setObjectName("railButton")
        btn.setIcon(icon_fn())
        btn.setIconSize(QSize(13, 13))
        btn.setToolTip(tip)
        btn.clicked.connect(handler)
        layout.addWidget(btn, alignment=Qt.AlignHCenter | Qt.AlignTop)
        layout.addStretch(1)
        return rail

    def _build_title_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("titleBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 8, 12, 8)
        layout.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.breadcrumb_label = QLabel("")
        self.breadcrumb_label.setObjectName("breadcrumb")
        title_col.addWidget(self.breadcrumb_label)
        # In place of the breadcrumb on a page that another one leads to, where it needs no width of its own.
        self.back_button = QPushButton()
        self.back_button.clicked.connect(self._go_back)
        self.back_button.hide()
        title_col.addWidget(self.back_button, alignment=Qt.AlignLeft)
        self.scene_title_label = QLabel("Select a mission")
        self.scene_title_label.setObjectName("sceneTitle")
        self.scene_subtitle_label = QLabel("")
        self.scene_subtitle_label.setObjectName("sceneSubtitle")
        self.scene_subtitle_label.setWordWrap(True)
        title_col.addWidget(self.scene_title_label)
        title_col.addWidget(self.scene_subtitle_label)
        layout.addLayout(title_col, stretch=1)

        layout.addWidget(self._build_compute_status(), alignment=Qt.AlignVCenter)
        self._view_controls_widget = self._build_view_controls()
        layout.addWidget(self._view_controls_widget, alignment=Qt.AlignVCenter)

        return bar

    def _build_compute_status(self) -> QWidget:
        """Real-state badges only, no fabricated telemetry: this app runs one
        blocking compute-and-export call per mission on a background thread
        (see _start_loading), not a live generation-by-generation optimizer
        loop, so there's no genuine eval-rate/generation counter to show.
        What *is* real: whether a scene is idle/loading/ready/failed, how
        long the last load took, and a one-time CPU/GPU capability probe
        (orbitopt.core.gpu.GPU_AVAILABLE, see BackendProbeWorker)."""
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)

        self.load_status_badge = StatusBadge("idle", "IDLE")
        self.load_status_badge.setToolTip("Current mission scene load state")
        row.addWidget(self.load_status_badge)

        # Shown once orbitopt's source changed on disk (see _check_source).
        self.reload_button = QPushButton("Code changed · Reload")
        self.reload_button.setObjectName("reloadBanner")
        self.reload_button.clicked.connect(self._reload_mission)
        self.reload_button.setVisible(False)
        row.addWidget(self.reload_button)

        # Always on screen for a mission, so "not checked" can't be mistaken
        # for verified; click it for the reports.
        self.verification_badge = StatusBadge("idle", "")
        self.verification_badge.setToolTip("High-fidelity verification of this trajectory -- click for the reports")
        self.verification_badge.mousePressEvent = lambda _e: self._show_verification_tab()
        self.verification_badge.setVisible(False)
        row.addWidget(self.verification_badge)

        # Shown only while a candidate other than the exported trajectory is
        # selected: its arc is screening fidelity and was never verified, so
        # the verification badge beside it must not read as its status.
        self.selection_badge = StatusBadge("warning", "")
        self.selection_badge.mousePressEvent = lambda _e: self._show_verification_tab()
        self.selection_badge.setVisible(False)
        row.addWidget(self.selection_badge)

        self.backend_badge = StatusBadge("idle", "…")
        self.backend_badge.setToolTip(
            "Whether this environment has a usable CUDA/CuPy backend "
            "(orbitopt.core.gpu) -- probed once at startup"
        )
        row.addWidget(self.backend_badge)

        self.load_time_metric = MetricRow("Load", "—", "s")
        self.load_time_metric.setToolTip("Wall-clock time for the most recent mission load")
        row.addWidget(self.load_time_metric)

        return box

    def _build_view_controls(self) -> QWidget:
        """KSP-style camera view presets -- snap the camera to a fixed
        orthographic angle without hunting for it by dragging. Pressing the
        same preset a second time flips it to the opposite side (see
        _apply_axis_view) -- Top a second time looks up from below, etc."""
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        label = QLabel("VIEW")
        label.setObjectName("viewLabel")
        row.addWidget(label)

        for text, handler, tip in (
            ("Top", self._view_top, "Top-down (look along −Z); press again to flip to bottom-up"),
            ("Front", self._view_front, "Front (look along −Y); press again to flip to back"),
            ("Side", self._view_side, "Side (look along −X); press again to flip to the other side"),
            ("Iso", self._view_iso, "Isometric; press again to flip to the opposite corner"),
        ):
            btn = QPushButton(text)
            btn.setObjectName("viewButton")
            btn.setToolTip(tip)
            btn.clicked.connect(handler)
            row.addWidget(btn)

        sep = QFrame()
        sep.setObjectName("viewSep")
        sep.setFrameShape(QFrame.VLine)
        row.addWidget(sep)

        self.track_btn = QPushButton("Track")
        self.track_btn.setObjectName("viewButton")
        self.track_btn.setCheckable(True)
        self.track_btn.setToolTip("Keep the selected body centered as time advances (T)")
        self.track_btn.toggled.connect(self._set_tracking)
        row.addWidget(self.track_btn)

        help_sep = QFrame()
        help_sep.setObjectName("viewSep")
        help_sep.setFrameShape(QFrame.VLine)
        row.addWidget(help_sep)

        # Less-frequently-used view settings (face-lock reference, reset
        # camera, panel visibility) live in a compact popover behind this
        # gear icon instead of sitting inline -- keeps the header lean per
        # the design brief ("controls should not cut into the main view" / low chrome), while Top/
        # Front/Side/Iso/Track above stay inline since camera navigation is
        # frequent enough to earn permanent screen space.
        self.view_controls_popover = self._build_view_controls_popover()
        self.view_controls_btn = QPushButton()
        self.view_controls_btn.setObjectName("pixelIconButton")
        self.view_controls_btn.setIcon(icons.gear_icon())
        self.view_controls_btn.setIconSize(QSize(13, 13))
        self.view_controls_btn.setToolTip("View controls — face-lock, reset camera, panels")
        self.view_controls_btn.clicked.connect(self._toggle_view_controls_popover)
        row.addWidget(self.view_controls_btn)

        self.shortcuts_btn = QPushButton()
        self.shortcuts_btn.setObjectName("helpButton")
        self.shortcuts_btn.setIcon(icons.keyboard_icon())
        self.shortcuts_btn.setIconSize(QSize(13, 13))
        self.shortcuts_btn.setToolTip("Keyboard shortcuts (F1)")
        self.shortcuts_btn.clicked.connect(self._show_shortcuts_dialog)
        row.addWidget(self.shortcuts_btn)
        return box

    def _build_view_controls_popover(self) -> ViewControlsPopover:
        popover = ViewControlsPopover(self)
        # Qt.Popup makes this its own top-level window, which (like
        # _show_shortcuts_dialog's QDialog) does not inherit self's
        # stylesheet automatically -- set it explicitly.
        popover.setStyleSheet(stylesheet())
        layout = QVBoxLayout(popover)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        cam_label = QLabel("CAMERA")
        cam_label.setObjectName("menuSectionLabel")
        layout.addWidget(cam_label)

        face_row = QHBoxLayout()
        face_label = QLabel("FACE LOCK")
        face_label.setObjectName("viewLabel")
        face_row.addWidget(face_label)
        self.lock_combo = QComboBox()
        self.lock_combo.setObjectName("lockCombo")
        self.lock_combo.setToolTip(
            "While tracking, keep this body lined up behind the tracked body "
            "instead of an arbitrary offset direction -- e.g. track a "
            "spacecraft, lock to Earth, and Earth stays framed as the "
            "spacecraft moves"
        )
        self.lock_combo.addItem("None", None)
        self.lock_combo.currentIndexChanged.connect(self._on_lock_reference_changed)
        face_row.addWidget(self.lock_combo, stretch=1)
        layout.addLayout(face_row)

        reset_btn = QPushButton("Reset camera (R)")
        reset_btn.setObjectName("viewButton")
        reset_btn.clicked.connect(self._reset_camera_from_popover)
        layout.addWidget(reset_btn)

        sep = QFrame()
        sep.setObjectName("viewSep")
        sep.setFrameShape(QFrame.HLine)
        layout.addWidget(sep)

        panels_label = QLabel("PANELS")
        panels_label.setObjectName("menuSectionLabel")
        layout.addWidget(panels_label)

        rail_btn = QPushButton("Toggle mission rail")
        rail_btn.setObjectName("viewButton")
        rail_btn.clicked.connect(lambda: (self._toggle_sidebar(), popover.close()))
        layout.addWidget(rail_btn)

        inspector_btn = QPushButton("Toggle inspector (I)")
        inspector_btn.setObjectName("viewButton")
        inspector_btn.clicked.connect(lambda: (self._toggle_info_panel(), popover.close()))
        layout.addWidget(inspector_btn)

        popover.setFixedWidth(210)
        return popover

    def _reset_camera_from_popover(self):
        if self._plotter is not None:
            self._plotter.reset_camera()
            self._plotter.render()
        self.view_controls_popover.close()

    def _toggle_view_controls_popover(self):
        popover = self.view_controls_popover
        if popover.isVisible():
            popover.close()
            return
        btn = self.view_controls_btn
        anchor = btn.mapToGlobal(btn.rect().bottomRight())
        popover.adjustSize()
        anchor.setX(anchor.x() - popover.width())
        popover.move(anchor)
        popover.show()

    def _build_loading_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("loadingPage")
        layout = QVBoxLayout(page)
        layout.addStretch(1)

        spinner_row = QHBoxLayout()
        spinner_row.addStretch(1)
        self._spinner = SpinnerWidget(diameter=68)
        spinner_row.addWidget(self._spinner)
        spinner_row.addStretch(1)
        layout.addLayout(spinner_row)

        self._loading_label = QLabel("Loading…")
        self._loading_label.setObjectName("loadingLabel")
        self._loading_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._loading_label)

        layout.addStretch(1)
        return page

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("&File")
        open_action = file_menu.addAction("Open scene file…")
        open_action.triggered.connect(self._open_file)
        self.reload_action = file_menu.addAction("Reload / restart with edited code")
        self.reload_action.setShortcut(QKeySequence("Ctrl+R"))  # Cmd+R on macOS
        self.reload_action.triggered.connect(self._reload_mission)
        preferences_action = file_menu.addAction("Preferences…", self._open_preferences)
        preferences_action.setMenuRole(QAction.PreferencesRole)   # macOS: the application menu
        preferences_action.setShortcuts(preferences_shortcuts())   # Cmd+, on macOS, Ctrl+, elsewhere
        quit_action = file_menu.addAction("Quit")
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)  # Cmd+Q / Ctrl+Q
        quit_action.triggered.connect(self.close)

        play_menu = self.menuBar().addMenu("&Playback")
        self.play_action = play_menu.addAction("Play / Pause", lambda: self._toggle_play(+1))
        self.play_action.setShortcut(QKeySequence(Qt.Key_Space))
        play_menu.addAction("Play backwards / Pause", lambda: self._toggle_play(-1)).setShortcut(
            QKeySequence("Shift+Space"))
        play_menu.addAction("Step forward", lambda: self._step_time(+1)).setShortcut(QKeySequence(Qt.Key_Right))
        play_menu.addAction("Step back", lambda: self._step_time(-1)).setShortcut(QKeySequence(Qt.Key_Left))
        play_menu.addAction("Step forward (fine)", lambda: self._step_time(+0.1)).setShortcut(QKeySequence("Alt+Right"))
        play_menu.addAction("Step back (fine)", lambda: self._step_time(-0.1)).setShortcut(QKeySequence("Alt+Left"))
        play_menu.addAction("Restart", self._restart_timeline).setShortcut(QKeySequence(Qt.Key_Home))
        play_menu.addSeparator()
        # KSP's warp keys: . / , step through the warp levels, / is real time.
        play_menu.addAction("Warp up", lambda: self.timeline_bar.step_warp(+1)).setShortcut(QKeySequence("."))
        play_menu.addAction("Warp down", lambda: self.timeline_bar.step_warp(-1)).setShortcut(QKeySequence(","))
        play_menu.addAction("Real time (1×)", lambda: self.timeline_bar.set_warp(1.0)).setShortcut(QKeySequence("/"))
        play_menu.addAction("Faster (fine)", lambda: self.timeline_bar.nudge_speed(+1)).setShortcut(QKeySequence("]"))
        play_menu.addAction("Slower (fine)", lambda: self.timeline_bar.nudge_speed(-1)).setShortcut(QKeySequence("["))
        play_menu.addSeparator()
        next_event_action = play_menu.addAction("Next event", lambda: self._seek_relative_event(+1))
        next_event_action.setShortcut(QKeySequence("Shift+Right"))
        prev_event_action = play_menu.addAction("Previous event", lambda: self._seek_relative_event(-1))
        prev_event_action.setShortcut(QKeySequence("Shift+Left"))
        play_menu.addSeparator()
        # The zoomable timeline track (timeline_bar.TimelineTrack).
        play_menu.addAction("Zoom timeline in", lambda: self.timeline_bar.track.zoom(2)).setShortcut(QKeySequence("="))
        play_menu.addAction("Zoom timeline out", lambda: self.timeline_bar.track.zoom(0.5)).setShortcut(QKeySequence("-"))
        play_menu.addAction("Fit whole mission", lambda: self.timeline_bar.track.fit()).setShortcut(QKeySequence("0"))
        play_menu.addAction("Go to time…", self.timeline_bar.focus_time_box).setShortcut(QKeySequence("G"))

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction("Top view", self._view_top)
        view_menu.addAction("Front view", self._view_front)
        view_menu.addAction("Side view", self._view_side)
        view_menu.addAction("Isometric view", self._view_iso)
        reset_action = view_menu.addAction("Reset camera")
        reset_action.setShortcut(QKeySequence("R"))
        reset_action.triggered.connect(lambda: self._plotter is not None and (self._plotter.reset_camera(), self._plotter.render()))
        view_menu.addSeparator()
        focus_action = view_menu.addAction("Focus selected body", self._focus_selected)
        focus_action.setShortcut(QKeySequence("M"))
        self.track_action = view_menu.addAction("Track selected body")
        self.track_action.setCheckable(True)
        self.track_action.setShortcut(QKeySequence("T"))
        self.track_action.toggled.connect(self._set_tracking)
        # KSP-style flight data (height, speed, delta-v) next to each vehicle.
        self.labels_action = view_menu.addAction("Flight data labels")
        self.labels_action.setCheckable(True)
        self.labels_action.setChecked(True)
        self.labels_action.setShortcut(QKeySequence("L"))
        self.labels_action.toggled.connect(lambda _on: self._plotter is not None and self._refresh_view())
        from orbitopt.viz.earth_tiles import tiles_enabled

        self.imagery_action = view_menu.addAction("High-res Earth imagery (EOX Sentinel-2)")
        self.imagery_action.setCheckable(True)
        self.imagery_action.setChecked(tiles_enabled())
        self.imagery_action.setToolTip("Stream 10 m satellite imagery for the part of Earth in view "
                                       "(downloads tiles, cached on disk)")
        self.imagery_action.toggled.connect(self._on_imagery_toggled)
        # KSP map view: Tab / Shift+Tab cycle the focus target.
        focus_next = view_menu.addAction("Focus next (Tab)", lambda: self._cycle_focus(+1))
        focus_next.setShortcut(QKeySequence(Qt.Key_Tab))
        focus_next.setShortcutContext(Qt.ApplicationShortcut)
        focus_prev = view_menu.addAction("Focus previous (⇧Tab)", lambda: self._cycle_focus(-1))
        focus_prev.setShortcut(QKeySequence(Qt.SHIFT | Qt.Key_Backtab))
        focus_prev.setShortcutContext(Qt.ApplicationShortcut)
        self._focus_actions = (focus_next, focus_prev)
        view_menu.addSeparator()
        view_menu.addAction("Toggle missions panel", self._toggle_sidebar)
        info_toggle_action = view_menu.addAction("Toggle body-info panel", self._toggle_info_panel)
        info_toggle_action.setShortcut(QKeySequence("I"))

        help_menu = self.menuBar().addMenu("&Help")
        self.tutorials_menu = help_menu.addMenu("Tutorials")
        self.tutorial_actions: dict[str, QAction] = {}
        for entry in TUTORIAL_CATALOG:
            action = self.tutorials_menu.addAction(
                entry.menu_label, lambda _checked=False, tid=entry.id: self._start_tutorial(tid))
            self.tutorial_actions[entry.id] = action
        self.tutorial_action = self.tutorial_actions["first_tour"]
        shortcuts_action = help_menu.addAction("Keyboard Shortcuts…", self._show_shortcuts_dialog)
        shortcuts_action.setShortcut(QKeySequence(Qt.Key_F1))
        help_menu.addSeparator()
        self.guide_action = help_menu.addAction("User Guide", lambda: self._open_help_link("guide"))
        help_menu.addAction("orbitopt Website", lambda: self._open_help_link("website"))
        help_menu.addAction("README on GitHub", lambda: self._open_help_link("readme"))

    # ----------------------------------------------------------------- Help
    # Every entry here matches an actual wired shortcut (see _build_menu
    # above) or a documented mouse gesture (see _on_card_clicked) -- kept as
    # one static list so this panel can't silently drift out of sync with
    # what the app actually does.
    _SHORTCUTS = [
        ("Space / ⇧Space", "Play / play backwards (the same key again pauses)"),
        ("← / →", "Step back / forward (1% of the visible timeline)"),
        ("Alt+← / →", "Fine step (0.1% of the visible timeline)"),
        ("Shift-drag on timeline", "Scrub 10× finer; drag the playhead to nudge it"),
        ("Shift+← / →", "Previous / next mission event"),
        ("Home", "Restart timeline"),
        ("= / - / 0", "Zoom the timeline in / out / fit the whole mission"),
        ("G", "Go to time: type T+22:32:34, +30s, 6m35s or a UTC date"),
        ("Scroll on timeline", "Zoom about the cursor (sideways / right-drag: pan)"),
        (", / .", "Time warp down / up a KSP level (1×, 5×, 10×, 50×, … 10M×)"),
        ("/", "Back to real time (1×)"),
        ("[ / ]", "Fine-tune time warp"),
        ("Tab / ⇧Tab", "Cycle focus: spacecraft, then bodies (KSP map view)"),
        ("T", "Track selected body"),
        ("L", "Flight data labels (height, speed, Δv) on / off"),
        ("M", "Focus (zoom to) selected body"),
        ("R", "Reset camera"),
        ("I", "Toggle inspector (body-info) panel"),
        ("F1", "Show this panel"),
        ("Ctrl+0 / ⌘0", "Research, the home page"),
        ("Ctrl+1–4 / ⌘1–4", "The Advanced workspaces, in menu order"),
        ("Ctrl+K / ⌘K", "Open command palette"),
        ("Ctrl+R / ⌘R", "Reload the mission with edited code (new compute worker)"),
        ("Ctrl+, / ⌘,", "Preferences: model connection and solver planner"),
        ("Ctrl+Q / ⌘Q", "Quit"),
        ("Click", "Select a body"),
        ("Ctrl/⌘-click", "Measure distance to another body"),
    ]

    def help_url(self, which: str) -> QUrl:
        """Where Help > User Guide / Website / README points. The guide is a
        page of the Jekyll docs site (docs/guide.md), so it opens on the
        website: the source checkout holds Markdown, not a viewable page."""
        if which == "guide":
            return QUrl(f"{WEBSITE_URL}guide.html")
        if which == "website":
            return QUrl(WEBSITE_URL)
        return QUrl(f"{REPOSITORY_URL}/blob/main/README.md")

    def _open_help_link(self, which: str) -> None:
        url = self.help_url(which)
        if not QDesktopServices.openUrl(url):
            self.statusBar().showMessage(f"Could not open {url.toString()}")

    def _show_shortcuts_dialog(self):
        """A QDialog is its own top-level window, so it does not inherit
        self's stylesheet automatically -- set it explicitly so this panel
        matches the rest of the app instead of falling back to the OS
        default look. Built once and reused (cached on
        self._shortcuts_dialog) since its content is static."""
        if getattr(self, "_shortcuts_dialog", None) is None:
            dialog = QDialog(self)
            dialog.setObjectName("shortcutsDialog")
            dialog.setWindowTitle("Keyboard Shortcuts")
            dialog.setStyleSheet(stylesheet())

            outer = QVBoxLayout(dialog)
            outer.setContentsMargins(22, 20, 22, 20)
            outer.setSpacing(14)

            title = QLabel("KEYBOARD SHORTCUTS")
            title.setObjectName("sectionHeader")
            outer.addWidget(title)

            grid = QGridLayout()
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(8)
            for row, (key, desc) in enumerate(self._SHORTCUTS):
                cap = QLabel(key)
                cap.setObjectName("keyCap")
                cap.setAlignment(Qt.AlignCenter)
                grid.addWidget(cap, row, 0)
                label = QLabel(desc)
                label.setObjectName("shortcutDesc")
                grid.addWidget(label, row, 1)
            outer.addLayout(grid)

            close_btn = QPushButton("Close")
            close_btn.setObjectName("viewButton")
            close_btn.clicked.connect(dialog.close)
            close_row = QHBoxLayout()
            close_row.addStretch(1)
            close_row.addWidget(close_btn)
            outer.addLayout(close_row)

            self._shortcuts_dialog = dialog
        self._shortcuts_dialog.show()
        self._shortcuts_dialog.raise_()
        self._shortcuts_dialog.activateWindow()

    # -------------------------------------------------------- Panels / camera
    def _toggle_sidebar(self):
        self._toggle_side(self.left_stack, "_left_w", 0, self._LEFT_MIN)

    def _toggle_info_panel(self):
        self._toggle_side(self.right_stack, "_right_w", 2, self._RIGHT_MIN)

    def _sync_panel_toggles(self) -> None:
        self.workspace_bar.set_panel_open("left", self.left_stack.currentIndex() == 0)
        self.workspace_bar.set_panel_open("right", self.right_stack.currentIndex() == 0)

    def _toggle_side(self, stack: QStackedWidget, width_attr: str, index: int, min_w: int):
        """Collapse a splitter side to its rail, or expand it back. Collapsing
        remembers the current drag width; expanding restores it and takes the
        space back from the center view."""
        if stack.currentIndex() == 0:
            sizes = self.splitter.sizes()
            setattr(self, width_attr, max(sizes[index], min_w))
            stack.setCurrentIndex(1)
            stack.setFixedWidth(self._RAIL_W)
            # QSplitter won't reflow just because a child's max width changed --
            # hand the freed space to the center view explicitly.
            sizes[1] += sizes[index] - self._RAIL_W
            sizes[index] = self._RAIL_W
            self.splitter.setSizes(sizes)
        else:
            stack.setMaximumWidth(16777215)
            stack.setMinimumWidth(min_w)
            stack.setCurrentIndex(0)
            sizes = self.splitter.sizes()
            target = getattr(self, width_attr)
            sizes[1] = max(200, sizes[1] - (target - sizes[index]))
            sizes[index] = target
            self.splitter.setSizes(sizes)
        self._sync_panel_toggles()

    def _view_top(self):
        self._apply_axis_view("xy")

    def _view_front(self):
        self._apply_axis_view("xz")

    def _view_side(self):
        self._apply_axis_view("yz")

    def _view_iso(self):
        self._apply_axis_view("isometric")

    def _apply_axis_view(self, axis: str):
        """Snap to a canonical camera preset along ``axis`` (one of the
        pyvista Plotter.view_{xy,xz,yz,isometric} names) -- each of those
        only ever looks from one fixed direction (e.g. Top is always
        look-down-from-above), so on its own there's no way to see the
        opposite side (e.g. a look-up-from-below "Bottom" view) short of
        manually dragging there. Pressing the *same* preset again instead
        flips to its negative direction (pyvista's own `negative=` param on
        each view_* method) -- Top/Top flips between above and below,
        Front/Front between front and back, Side/Side between the two
        sides, Iso/Iso between the two isometric corners -- so every preset
        button doubles as its own up-down/front-back/left-right flip.
        Picking a *different* preset always starts from its canonical
        (non-flipped) side, regardless of whatever was flipped before.
        """
        if self._plotter is None:
            return
        if self._view_axis == axis:
            self._view_negative = not self._view_negative
        else:
            self._view_axis = axis
            self._view_negative = False
        getattr(self._plotter, f"view_{axis}")(negative=self._view_negative)
        self._plotter.render()

    def _on_card_clicked(self, body_id: str, measure: bool):
        """Plain click selects (focus/track anchor); ⌘/Ctrl-click picks the
        second body to measure a distance to."""
        if measure:
            self.state.toggle_measure_partner(body_id)
        else:
            self._select_body(body_id)

    def _select_body(self, body_id: str):
        """Select a body: remember it as the focus/track target (the inspector
        highlights its card from state.selection_changed) and center the
        camera on it once. A plain select also clears any pending distance
        measurement."""
        # A plain select recenters but doesn't zoom (that's what M is for) --
        # if a previous M-zoom is still active for a different body, drop it
        # rather than leave a stale "press M to restore" state pointing at
        # a camera position framed for a body that's no longer selected.
        self._focus_zoomed = False
        self._pre_focus_camera = None
        self.state.select_body(body_id)
        self.renderer.track_body(body_id, self.state.time, reference_body_id=self._lock_reference_body_id)
        self.statusBar().showMessage(
            f"Focused {self.state.body(body_id)['name']} — ⌘/Ctrl-click another to measure"
        )

    def _focus_from_strip(self, body_id: str):
        body = self.state.body(body_id)
        behind = "earth" if self.state.body("earth") and body.get("kind") in ("site", "spacecraft") else None
        self._focus_on(body_id, frame_behind=behind)

    def _update_measure(self, render: bool = True):
        """Redraw the measurement line + readout for the current (A, B) pair, or
        clear it if a full pair isn't selected. Called on selection changes and
        every timeline step so the distance tracks the bodies as they move.
        ``render=False`` for the hot playback-tick path -- see _refresh_view,
        which batches its scene mutations into one render instead of one each."""
        if self._plotter is None:
            self.inspector.hide_measure()
            return
        a, b = self.state.selected_body_id, self.state.measure_body_id
        if a and b:
            dist = self._renderer.measure_line(a, b, self.state.time, render=render)
            self.inspector.show_measure(dist)
        else:
            self._renderer.clear_measure_line(render=render)
            self.inspector.hide_measure()

    def _focus_selected(self):
        """KSP-style focus (the M shortcut): the first press zooms the camera
        in on the selected body, remembering exactly where the camera was so
        a second press zooms back out to that same view -- not a fixed
        reset, an actual toggle. Selecting a different body (see
        _select_body) or loading a new scene (see _apply_scene) drops the
        saved state, so M always starts a fresh zoom-in on whatever's
        currently selected rather than "restoring" an unrelated old view."""
        selected = self.state.selected_body_id
        if not selected:
            self.statusBar().showMessage("Select a body first — click its card")
            return
        if self._focus_zoomed:
            if self._pre_focus_camera is not None:
                position, focal_point, up = self._pre_focus_camera
                cam = self.plotter.camera
                cam.position = position
                cam.focal_point = focal_point
                cam.up = up
                self.plotter.render()
            self._focus_zoomed = False
            self._pre_focus_camera = None
        else:
            cam = self.plotter.camera
            self._pre_focus_camera = (tuple(cam.position), tuple(cam.focal_point), tuple(cam.up))
            self.renderer.zoom_to_body(selected, self.state.time)
            self._focus_zoomed = True

    # ------------------------------------------------------- Viewport click
    # Clicking a body directly in the 3D view (not just its card) selects and
    # focuses it in one gesture -- the brentmcnatt.com-style "click a planet"
    # interaction. This has to distinguish a genuine click from the start of
    # a click-and-drag camera orbit, since VTK's own left-button-press fires
    # immediately on press, before any drag happens. So picking is done by
    # hand, at release: record the press position, and only actually pick
    # (at the release position) if the pointer barely moved in between --
    # otherwise this was a drag, not a click, and does nothing.
    _VIEWPORT_CLICK_TOLERANCE_PX = 4

    def _install_viewport_picking(self):
        # "cell" (vtkCellPicker) does a geometric ray/mesh intersection test
        # against the actual actor geometry -- unlike "prop" (vtkPropPicker,
        # a hardware/selection-buffer pick), it doesn't depend on reading
        # back a rendered frame, so it isn't sensitive to render/composite
        # timing. Also gets pyvista's own default 2.5%-of-window tolerance
        # (see RenderWindowInteractor.picker's setter), which forgives a
        # near-miss on a small body the same way a real click naturally would.
        self.plotter.iren.picker = "cell"
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_viewport_left_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_viewport_left_release)
        # The burn arrow's length follows the camera distance; re-size it when
        # an interaction (orbit, zoom) ends, or a zoom while paused leaves the
        # previous, now-huge arrow filling the view.
        self.plotter.iren.add_observer("EndInteractionEvent", lambda *_a: self._resize_maneuver_arrow())
        self.plotter.iren.add_observer("MouseWheelForwardEvent", lambda *_a: self._resize_maneuver_arrow())
        self.plotter.iren.add_observer("MouseWheelBackwardEvent", lambda *_a: self._resize_maneuver_arrow())

    def _on_viewport_left_press(self, *_args):
        self._viewport_press_pos = self.plotter.iren.interactor.GetEventPosition()

    def _on_viewport_left_release(self, *_args):
        press_pos = self._viewport_press_pos
        self._viewport_press_pos = None
        if press_pos is None or self.state.scene is None:
            return
        x, y = self.plotter.iren.interactor.GetEventPosition()
        if (x - press_pos[0]) ** 2 + (y - press_pos[1]) ** 2 > self._VIEWPORT_CLICK_TOLERANCE_PX ** 2:
            return  # the pointer moved -- this was a camera-orbit drag, not a click
        picker = self.plotter.iren.picker
        picker.Pick(x, y, 0, self.plotter.renderer)
        body_id = self.renderer.body_id_for_actor(picker.GetActor())
        if self.state.body(body_id) is None:
            return
        if QApplication.keyboardModifiers() & (Qt.ControlModifier | Qt.MetaModifier):
            self.state.toggle_measure_partner(body_id)
            return
        # Same lightweight-select-then-toggle-focus composition as pressing M
        # after clicking a card, just in one gesture: selecting a *different*
        # body always focuses in (see _select_body resetting _focus_zoomed);
        # clicking the *same*, already-focused body again toggles back out,
        # matching the M shortcut's own zoom in/out toggle instead of
        # zooming in further on every repeat click.
        if body_id != self.state.selected_body_id:
            self._select_body(body_id)
        self._focus_selected()

    def _set_tracking(self, on: bool):
        """Turn continuous tracking on/off, keeping the button and menu item in
        sync (either can drive this)."""
        self._tracking = bool(on)
        for w in (self.track_btn, self.track_action):
            w.blockSignals(True)
            w.setChecked(self._tracking)
            w.blockSignals(False)
        if self._tracking:
            selected = self.state.selected_body_id
            if selected:
                self.renderer.track_body(selected, self.state.time, reference_body_id=self._lock_reference_body_id)
                self.statusBar().showMessage(f"Tracking {self.state.body(selected)['name']}")
            else:
                self.statusBar().showMessage("Select a body to track — click its card")
        else:
            self.statusBar().showMessage("Tracking off")

    def _on_lock_reference_changed(self, _index: int):
        """The FACE dropdown: lock the camera's offset direction so this body
        stays lined up behind whatever's selected (see SceneRenderer.track_body).
        Applies immediately -- once, to the current selection -- whether or not
        continuous Track is on, so e.g. picking "Earth" here re-orients an
        already M-zoomed view right away."""
        self._lock_reference_body_id = self.lock_combo.currentData()
        selected = self.state.selected_body_id
        if selected:
            self.renderer.track_body(selected, self.state.time, reference_body_id=self._lock_reference_body_id)

    def _update_tracking(self, dt: float | None = None, render: bool = True):
        """Follow the tracked body after a timeline change, if tracking is on.
        ``dt`` is passed through for smoothing on continuous playback ticks;
        omitted (snaps instantly) for a manual slider drag. ``render=False``
        for the hot playback-tick path -- see _refresh_view."""
        selected = self.state.selected_body_id
        if self._tracking and selected:
            self.renderer.track_body(
                selected, self.state.time, dt=dt,
                reference_body_id=self._lock_reference_body_id, render=render,
            )

    # ------------------------------------------------------------- Missions
    def _populate_builtin_missions(self, *, auto_select: bool = True):
        # Sourced from orbitopt.scenes.missions -- the registry shared with the CLI,
        # so a mission (built-in or a third-party plugin) added there shows up
        # here with no separate list to keep in sync.
        missions = list_missions()
        for mission in missions:
            self._loaders[mission.title] = mission.load
            self._mission_ids[mission.title] = mission.id
            self.sidebar.add_mission(mission.title, mission.title, mission.title)
        if auto_select and self.sidebar.count():
            self.sidebar.select_row(0)

    def _open_file(self):
        if self._loading:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open scene JSON", "", "Scene files (*.json)")
        if not path:
            return
        self._open_scene_file(path, os.path.basename(path))

    def _open_from_research(self, path: str, label: str) -> None:
        """Show a scene of the Research page. Planning a launch again rewrites its file, so an old one is dropped."""
        if self._loading:
            return
        key = os.path.abspath(path)
        try:
            written = os.stat(key).st_mtime_ns
        except OSError as error:
            self.statusBar().showMessage(f"The scene cannot be read: {error}")
            return
        if self._research_scenes.get(key) != written:
            self._scene_cache.pop(key, None)
        self._research_scenes[key] = written
        self._open_scene_file(path, label)

    def _open_flight_from_research(self, run_dir: str, label: str) -> None:
        """Show a flown ascent of the Research page in Runs, whether or not its folder is watched there."""
        if self._loading:
            return
        self._leave_home()
        self._leave_optimize()
        self._leave_environment()
        self._leave_multibody()
        key = FLIGHT_RUN_KEY_PREFIX + str(Path(run_dir).resolve())
        self._research_flights.add(key)
        # Shown without the signals that would first load the run that was open before.
        self._flightlab_active = True
        nav = self.flightlab_nav
        for widget, show in ((nav, lambda: nav.show_page(nav.RUNS)),
                             (self.sidebar, lambda: self.sidebar.set_mode(self.sidebar.FLIGHTLAB))):
            widget.blockSignals(True)
            show()
            widget.blockSignals(False)
        nav.refresh()
        if not nav.select_path(run_dir, emit=False):
            nav.run_list.setCurrentRow(-1)
        self._on_flight_run_activated(run_dir, label)
        self._sync_workspace()

    def _open_builtin_mission(self, title: str) -> None:
        """A mission of the Research page's tree, by the title that is also its key in the list."""
        rows = self.sidebar.mission_list
        self._launch_mission_row(next(row for row in range(rows.count()) if rows.item(row).data(Qt.UserRole) == title))

    def _vehicle_beside_flight(self, name: str) -> None:
        """The Vehicle page of ``name`` with the newest listed flight that flew this very file, if there is one."""
        from orbitopt.flightlab.vehicle_catalog import catalog_paths
        from orbitopt.flightlab.vehicle_view import file_sha256

        if self._loading:
            return
        nav, wanted = self.flightlab_nav, file_sha256(catalog_paths()[name])
        flown = next((entry.path for entry in nav.entries if _flown_vehicle(entry.path) == wanted), None)
        if flown is None:
            nav.run_list.blockSignals(True)
            nav.run_list.setCurrentRow(-1)
            nav.run_list.blockSignals(False)
        else:
            nav.select_path(flown, emit=False)
        nav.vehicle_list.blockSignals(True)
        nav.vehicle_list.setCurrentRow(-1)   # so that the choice below counts as new, also a second time
        nav.vehicle_list.blockSignals(False)
        self._palette_vehicle(name)
        if flown is None:
            self.statusBar().showMessage(
                "No flight of this vehicle file was found, so only its own values are shown", 8000)

    def _compare_from_research(self, run_dir: str) -> None:
        """Set a flight of the Research page beside another one."""
        if self._loading:
            return
        self._leave_home()
        self._flightlab_active = True
        self.sidebar.blockSignals(True)   # its signal would load the last flight in 3D first
        self.sidebar.set_mode(self.sidebar.FLIGHTLAB)
        self.sidebar.blockSignals(False)
        self._show_flight_compare(run_dir)

    def _folders_with_work(self) -> list[Path]:
        """Every folder where one of the workspaces saves or looks, for the list of the Research page."""
        from PySide6.QtCore import QSettings

        settings = QSettings("orbitopt", "Mission Control")
        chosen = [settings.value(f"{workspace}/root") for workspace in ("robust", "multibody", "environment")]
        return [*records.other_folders(), *self.flightlab_nav.added_roots(), *map(Path, filter(None, chosen))]

    def _open_record_from_research(self, kind: str, directory: str) -> None:
        """Show work of the Research page's list on the page that made it."""
        if self._loading:
            return
        workspace = {records.OPTIMIZATION: OPTIMIZE, records.ROBUST: OPTIMIZE, records.MULTIBODY: MULTIBODY,
                     records.ENVIRONMENT: ENVIRONMENTS}[kind]
        self._on_workspace(workspace)
        if workspace == OPTIMIZE:
            self.optimize_workspace.open_run(Path(directory))
        else:
            page = {MULTIBODY: self.multibody_workspace, ENVIRONMENTS: self.environment_workspace}[workspace]
            page.show_directory(directory)

    def _open_scene_file(self, path: str, label: str) -> None:
        """Show a scene file in the 3D view and list it under ``label``, once."""
        if self._loading:
            return
        from orbitopt.scenes.scene_format import read_scene

        self._leave_home()
        self._leave_optimize()
        self._leave_environment()
        self._leave_multibody()
        if self.sidebar.mode != self.sidebar.MISSIONS:
            self.sidebar.set_mode(self.sidebar.MISSIONS)
        # Keyed by the full absolute path, not just the basename: two different
        # scene files that happen to share a filename (e.g. from different
        # folders) would otherwise collide in _loaders/_scene_cache, with the
        # second load silently overwriting the first's cache entry. The list
        # item's *displayed* text stays the short filename -- only the lookup
        # key is the full path.
        key = os.path.abspath(path)
        self._loaders[key] = (lambda p=path: read_scene(p))
        if not self.sidebar.is_listed(key):
            self.sidebar.add_mission(key, label, path)
        self.sidebar.select(key)

    def _on_mission_activated(self, key: str, label: str):
        if self._loading:
            return
        self._leave_home()
        self._set_playing(False)
        self._show_view()
        if key == self._active_key and key in self._scene_cache:
            return  # already on screen (e.g. switching back to its list)
        if key.startswith(FLIGHT_RUN_KEY_PREFIX):
            self._flight_active = (key, label)
        else:
            self._mission_active = (key, label)
        self._sync_workspace()
        self._active_key, self._active_label = key, label
        self._update_reload_button()

        if key in self._scene_cache:
            # A cached scene skips the ~10s compute but still stutters: applying
            # it runs SceneRenderer.load, which tears down and rebuilds every
            # VTK actor synchronously on the main thread. Show the loading page
            # first, then apply on the next event-loop turn so the page actually
            # paints before that blocking rebuild -- otherwise the swap and the
            # freeze happen in the same turn and the user sees only the freeze.
            self._begin_switch(f"Loading {label}…")
            scene = self._scene_cache[key]
            QTimer.singleShot(0, lambda: self._finish_cached(scene, key))
            return

        self._start_loading(key, label)

    def _on_sidebar_mode(self, mode: str):
        if mode == self.sidebar.FLIGHTLAB:
            self._show_flightlab()
        else:
            self._hide_flightlab()

    def _show_flightlab(self):
        """Flight Lab mode: the sidebar lists flight runs and the last one
        picked (or the newest) loads into the view, as a mission would."""
        self._set_playing(False)
        self._flightlab_active = True
        if self.sidebar.mode != self.sidebar.FLIGHTLAB:
            self.sidebar.set_mode(self.sidebar.FLIGHTLAB)
        self.statusBar().showMessage(FLIGHTLAB_SIDEBAR_LABEL)
        vehicle = self.flightlab_nav.current_vehicle()
        if self.flightlab_nav.page == self.flightlab_nav.VEHICLES and vehicle is not None:
            self._show_vehicle(vehicle)
            return
        key, label = self._flight_active
        if key is not None:
            self._on_mission_activated(key, label)
            return
        current = self.flightlab_nav.current_path()
        if current is not None:
            item = self.flightlab_nav.run_list.currentItem()
            self._on_flight_run_activated(str(current), item.text() if item else current.name)
        else:
            self.flightlab_nav.select_first()  # emits run_activated when there is a run

    def _hide_flightlab(self):
        """Back to Missions: the mission that was open comes back."""
        was_active = self._flightlab_active
        self._flightlab_active = False
        self._show_view()
        if self.sidebar.mode != self.sidebar.MISSIONS:
            self.sidebar.set_mode(self.sidebar.MISSIONS)
        key, label = self._mission_active
        if was_active and key is not None:
            self._on_mission_activated(key, label)

    # ------------------------------------------------------- Flight Lab runs
    def _on_flight_run_activated(self, run_dir: str, label: str):
        path = Path(run_dir).expanduser()
        key = FLIGHT_RUN_KEY_PREFIX + str(path.resolve())
        try:
            mtime = (path / "manifest.json").stat().st_mtime
        except OSError:
            mtime = None
        cached = self._flight_data.get(key)
        if cached is not None and cached[3] != mtime:  # the run was re-flown on disk
            self._scene_cache.pop(key, None)
            self._flight_data.pop(key, None)
        self._loaders[key] = lambda k=key, p=path: self._load_flight_run(k, p)
        self._on_mission_activated(key, f"{label} (Flight Lab run)")

    def _load_flight_run(self, key: str, run_dir: Path) -> dict:
        """Loader for a flight run (runs on the load thread, pure data): the
        run's scene for the view, plus its bundle/target/telemetry for the
        Flight and Telemetry tabs."""
        from orbitopt.flightlab.ui.flight_panel import load_flight_bundle
        from orbitopt.flightlab.ui.telemetry import load_run_scene

        run, scene = load_run_scene(run_dir, earth_texture=True)
        mtime = (run_dir / "manifest.json").stat().st_mtime
        self._flight_data[key] = (*load_flight_bundle(run_dir, run=run, scene=scene), mtime)
        return scene

    _FLIGHT_PANEL_W = 340

    def _sync_flight_panels(self, scene: dict) -> None:
        """Show the Flight / Telemetry tabs for a flight run, remove them otherwise."""
        data = self._flight_data.get(self._active_key) if self._active_key else None
        index = self.right_tabs.indexOf(self.flight_panel)
        inspector_index = self.right_tabs.indexOf(self.inspector)
        if data is None:
            if index >= 0:
                self.right_tabs.removeTab(index)
            if inspector_index < 0:
                self.right_tabs.insertTab(0, self.inspector, "Inspector")
                self.right_tabs.setCurrentWidget(self.inspector)
            self.flight_panel.clear()
            return
        bundle, target, channels, _mtime = data
        self.flight_panel.set_run(bundle, target, channels)
        if inspector_index >= 0:
            self.right_tabs.removeTab(inspector_index)
        if index < 0:
            self.right_tabs.insertTab(0, self.flight_panel, "Flight")
            # The launch summary and event table need more than the body
            # inspector's 260 px; take it from the 3D view, once.
            sizes = self.splitter.sizes()
            if self.right_stack.currentWidget() is self.right_tabs and sizes[2] < self._FLIGHT_PANEL_W:
                grow = min(self._FLIGHT_PANEL_W - sizes[2], max(0, sizes[1] - 600))
                self.splitter.setSizes([sizes[0], sizes[1] - grow, sizes[2] + grow])
        self.right_tabs.setCurrentWidget(self.flight_panel)
        timeline = scene.get("timeline") or {}
        self.telemetry_panel.set_channels(channels, float(timeline.get("min", 0.0)),
                                          float(timeline.get("max", 0.0)))
        self.chart_panel.insertTab(0, self.telemetry_panel, "Telemetry")
        self.chart_panel.setCurrentWidget(self.telemetry_panel)
        self.chart_panel.setVisible(True)
        self._on_flight_time(self.state.time)

    def _on_flight_time(self, t: float) -> None:
        if self.flight_panel.bundle is not None:
            self.flight_panel.set_time(t)
            self.telemetry_panel.set_time(t)

    def _seek_flight_time(self, t: float) -> None:
        """A key event or a telemetry chart asked for time ``t``."""
        self._set_playing(False)
        self.state.set_time(t)

    def _show_flight_compare(self, chosen: str | None = None):
        """The run comparison page (the only Flight Lab view that is not the
        3D scene): every listed run is offered on both sides, and ``chosen``
        is put on the first."""
        if self._loading:
            return
        self._set_playing(False)
        compare = self.flightlab_compare
        for entry in reversed(self.flightlab_nav.entries):
            compare.add_run(entry.path)
        paths = [e.path for e in self.flightlab_nav.entries]
        current = self.flightlab_nav.current_path()
        if chosen is not None:
            compare.add_run(chosen)
            compare.set_run("a", chosen)
            other = next((p for p in paths if p.resolve() != Path(chosen).resolve()), None)
            if other is not None:
                compare.set_run("b", other)
        elif compare.bundle_a is None and len(paths) >= 2:
            first = current if current is not None else paths[0]
            other = next(p for p in paths if p != first)
            compare.set_runs(first, other)
        self._compare_shown = True
        self._flight_page_index = self._flightlab_index
        self._set_scene_chrome(False)
        self.center_stack.setCurrentIndex(self._flightlab_index)
        self.chart_panel.hide()
        self.timeline_bar.hide()
        self.scene_title_label.setText("Compare runs")
        self.scene_subtitle_label.setText(FLIGHTLAB_COMPARE_SUBTITLE)
        self._sync_workspace()

    # ------------------------------------------------------- workspaces
    def _is_home(self) -> bool:
        return self._root_stack.currentWidget() is self.research_page

    def _show_home(self) -> None:
        """Show the Research page and pause background 3D timers."""
        if self._loading:
            return
        self._set_playing(False)
        self._rotation_timer.stop()
        self._tile_timer.stop()
        self._root_stack.setCurrentWidget(self.research_page)
        # Not on screen, so its wide timeline bar must not set the least width of the window.
        self.splitter.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._set_focus_keys(False)
        self.workspace_bar.set_workspace(HOME)
        self.workspace_bar.set_panel_enabled("left", False)
        self.workspace_bar.set_panel_enabled("right", False)
        self.statusBar().clearMessage()

    def _leave_home(self) -> None:
        """Switch from Research to the workspace splitter."""
        if not self._is_home():
            return
        self._set_focus_keys(True)
        self.splitter.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._root_stack.setCurrentWidget(self.splitter)
        if self._plotter is not None:
            self._rotation_timer.start()
            self._tile_timer.start()
        on_full_page = self.center_stack.currentIndex() in (self._optimize_index, self._environment_index,
                                                            self._multibody_index)
        self.workspace_bar.set_panel_enabled("left", not on_full_page)
        self.workspace_bar.set_panel_enabled("right", not self._compare_shown)

    def _set_focus_keys(self, on: bool) -> None:
        """Tab cycles the 3D focus in a workspace and moves between the fields of a form on Research."""
        for action in self._focus_actions:
            action.setEnabled(on)

    def _launch_mission_row(self, row: int) -> None:
        """Jump straight into mission ``row``."""
        if self._loading:
            return
        self._leave_home()
        self._leave_optimize()
        self._leave_environment()
        self._leave_multibody()
        if self.sidebar.mode != self.sidebar.MISSIONS:
            self.sidebar.set_mode(self.sidebar.MISSIONS)
        self._show_view()
        if not (0 <= row < self.sidebar.mission_list.count()):
            self._sync_workspace()
            return
        if self.sidebar.mission_list.currentRow() == row:
            item = self.sidebar.mission_list.item(row)
            key = item.data(Qt.UserRole)
            self._on_mission_activated(key, item.text())
        else:
            self.sidebar.select_row(row)

    def _current_workspace(self) -> str:
        if self._is_home():
            return HOME
        if self.center_stack.currentWidget() is self.optimize_host:
            return OPTIMIZE
        if self.center_stack.currentWidget() is self.environment_host:
            return ENVIRONMENTS
        if self.center_stack.currentWidget() is self.multibody_host:
            return MULTIBODY
        if self.sidebar.mode != self.sidebar.FLIGHTLAB:
            return MISSIONS
        if self._compare_shown and self.center_stack.currentWidget() is self.flightlab_compare:
            return COMPARE
        return VEHICLES if self.flightlab_nav.page == self.flightlab_nav.VEHICLES else RUNS

    def _sync_workspace(self) -> None:
        """Mirror the window's real state in the workspace bar and the
        breadcrumb (called wherever that state changes)."""
        ws = self._current_workspace()
        self.workspace_bar.set_workspace(ws)
        if ws == HOME:
            return
        trail = {MISSIONS: "Missions", RUNS: "Runs", VEHICLES: "Vehicles", COMPARE: "Compare",
                 OPTIMIZE: "Optimize", ENVIRONMENTS: "Environment",
                 MULTIBODY: "Multi-body"}[ws]
        leaf = ""
        if ws == MISSIONS:
            leaf = self._mission_active[1] or ""
        elif ws == RUNS:
            leaf = (self._flight_active[1] or "").removesuffix(" (Flight Lab run)")
        elif ws == VEHICLES:
            leaf = self.flightlab_nav.current_vehicle() or ""
        self.breadcrumb_label.setText(f"{trail}  ›  {leaf}".upper() if leaf else trail.upper())
        from_research = (ws == MISSIONS and self._mission_active[0] in self._research_scenes
                         or ws == RUNS and self._flight_active[0] in self._research_flights)
        self.back_button.setText("‹  Back to the mission card" if from_research else
                                 f"‹  Back to {'Optimize' if PARENT.get(ws) == OPTIMIZE else 'Research'}")
        self.back_button.setVisible(from_research or ws in PARENT)
        self.breadcrumb_label.setVisible(not (from_research or ws in PARENT))

    def _go_back(self) -> None:
        self._on_workspace(PARENT.get(self._current_workspace(), HOME))

    def _on_workspace(self, ws: str) -> None:
        """A workspace tab was clicked: drive the sidebar mode, the list page
        and the centre view to match."""
        if self._loading:
            self._sync_workspace()
            return
        if ws == HOME:
            self._show_home()
            return
        self._leave_home()
        nav = self.flightlab_nav
        if ws == OPTIMIZE:
            self._show_optimize()
            return
        if ws == ENVIRONMENTS:
            self._show_environment()
            return
        if ws == MULTIBODY:
            self._show_multibody()
            return
        self._leave_optimize()
        self._leave_environment()
        self._leave_multibody()
        if ws == MISSIONS:
            self.sidebar.set_mode(self.sidebar.MISSIONS)
            self._show_view()
            if self._mission_active[0] is None and self.sidebar.count():
                self.sidebar.select_row(0)
        elif ws == COMPARE:
            if self.sidebar.mode != self.sidebar.FLIGHTLAB:
                self.sidebar.set_mode(self.sidebar.FLIGHTLAB)
            self._show_flight_compare()
        else:
            nav.show_page(nav.VEHICLES if ws == VEHICLES else nav.RUNS)
            if self.sidebar.mode != self.sidebar.FLIGHTLAB:
                self.sidebar.set_mode(self.sidebar.FLIGHTLAB)
            elif ws == RUNS:
                self._show_view()
        self._sync_workspace()

    def _check_activity(self) -> None:
        pages = ((OPTIMIZE, "Optimize", self.optimize_workspace),
                 (ENVIRONMENTS, "Environment", self.environment_workspace),
                 (MULTIBODY, "Multi-body", self.multibody_workspace))
        active = tuple((key, name) for key, name, page in pages if page is not None and page.busy)
        if active != self._active_pages:
            finished = set(self._active_pages) - set(active)
            self._active_pages = active
            self._update_tasks()
            if finished:
                self.research_page.refresh_tasks()

    def _update_tasks(self) -> None:
        from orbitopt.viz.research.tasks import destinations

        snapshot = self.research_page.snapshot
        count, items = destinations(snapshot.runs if snapshot else (), self._visit_task)
        live = [PaletteItem("Running", name, "Open workspace", lambda k=key: self._on_workspace(k))
                for key, name in self._active_pages]
        self._task_items = live + items
        self._task_count = count + len(live)
        self.workspace_bar.tasks_button.setText(f"Tasks · {self._task_count} running" if self._task_count else "Tasks")
        if self.tasks.isVisible():
            self.tasks.update_items(self._task_items)
        if self.palette.isVisible():
            self.palette.update_items(self._palette_items())

    def _visit_task(self, directory: Path) -> None:
        if self._loading:
            self.statusBar().showMessage("Wait for the mission to load before opening a task.", 4000)
            return
        self._show_home()
        self.research_page.open_task(directory)

    def _open_tasks(self) -> None:
        self._check_activity()
        self.research_page.refresh_tasks()
        self.tasks.open_with(self._task_items)

    def _start_tutorial(self, tutorial_id: str = "first_tour") -> None:
        if self._loading:
            self.statusBar().showMessage("Wait for the mission to load before starting the tutorial.", 4000)
            return
        if tutorial_id == "first_tour":
            if self.tutorial_banner.active_id is not None:
                self.tutorial_banner.close_tutorial()
            self._show_home()
            self.research_page.tutorial.show_step()
            return
        self.research_page.tutorial.hide()
        spec, teardown = TUTORIAL_BUILDERS[tutorial_id](self)
        self.tutorial_banner.start(spec, teardown)

    def _palette_items(self) -> list[PaletteItem]:
        items = [PaletteItem("Workspace", "Research", "home: solve a tour, improve the method", self._show_home)]
        items.extend(PaletteItem("Workspace", label, tip, lambda k=key: self._on_workspace(k))
                     for key, label, tip in (
                         (MISSIONS, "Missions", "mission scenes"), (RUNS, "Runs", "flight runs"),
                         (VEHICLES, "Vehicles", "vehicle catalog"), (COMPARE, "Compare", "two runs side by side"),
                         (OPTIMIZE, "Optimize", "natural-language optimization"),
                         (ENVIRONMENTS, "Environment", "force-model stack comparisons"),
                         (MULTIBODY, "Multi-body", ("CR3BP trajectories, Hill regions, "
                                                     "orbit families, Poincare sections"))))
        items.append(PaletteItem("Workspace", "Robust", "the uncertainty of the Optimize problem",
                                 self._palette_uncertainty))
        items.append(PaletteItem("Workspace", "Open project workspace", "the Optimize project: tree, stages, one Run",
                                 lambda: self._on_workspace(OPTIMIZE)))
        items.append(PaletteItem("Settings", "Preferences", "model connection, model ID, solver planner",
                                 self._open_preferences))
        items.append(PaletteItem("Tasks", "View all tasks", "running, interrupted and saved work", self._open_tasks))
        for entry in TUTORIAL_CATALOG:
            items.append(PaletteItem("Tutorial", entry.palette_title, entry.palette_tip,
                                     lambda tid=entry.id: self._start_tutorial(tid)))
        sb = self.sidebar
        for i in range(sb.mission_list.count()):
            row = sb.mission_list.item(i)
            items.append(PaletteItem("Mission", row.text(), "", lambda r=i: self._palette_mission(r)))
        for entry in self.flightlab_nav.entries:
            items.append(PaletteItem("Run", entry.label, entry.detail,
                                     lambda e=entry: self._palette_run(e.path)))
        for name in self.flightlab_nav.vehicle_names():
            items.append(PaletteItem("Vehicle", name, "", lambda n=name: self._palette_vehicle(n)))
        items.extend(self._task_items)
        return items

    def _open_palette(self) -> None:
        self._check_activity()
        self.research_page.refresh_tasks()
        self.palette.open_with(self._palette_items())

    def _sync_research_connection(self) -> None:
        from PySide6.QtCore import QSettings

        from orbitopt.viz.optimize.settings import research_overrides

        self.research_page.set_connection(research_overrides(QSettings("orbitopt", "Mission Control")))

    def _open_preferences(self) -> None:
        """Preferences (Ctrl+, / Cmd+, and the palette). Its Connection section is the Optimize session's,
        so the first open builds that workspace, which applies the saved connection as it starts."""
        self._ensure_optimize_workspace()
        if self.optimize_workspace.session is None:   # no agent extras: the Optimize page says what to install
            self._on_workspace(OPTIMIZE)
            return
        self.preferences.open_section()

    def _palette_mission(self, row: int) -> None:
        self._launch_mission_row(row)

    def _palette_uncertainty(self) -> None:
        self._on_workspace(OPTIMIZE)
        if self.workspace_bar.workspace == OPTIMIZE and not self.optimize_workspace.missing:
            self.optimize_workspace.show_node("uncertainty")

    def _palette_run(self, path) -> None:
        self._leave_home()
        self._leave_optimize()
        self._leave_environment()
        self._leave_multibody()
        self.flightlab_nav.show_page(self.flightlab_nav.RUNS)
        if self.sidebar.mode != self.sidebar.FLIGHTLAB:
            self.sidebar.set_mode(self.sidebar.FLIGHTLAB)
        self.flightlab_nav.select_path(path)
        self._sync_workspace()

    def _palette_vehicle(self, name: str) -> None:
        self._leave_home()
        self._leave_optimize()
        self._leave_environment()
        self._leave_multibody()
        nav = self.flightlab_nav
        nav.show_page(nav.VEHICLES)
        if self.sidebar.mode != self.sidebar.FLIGHTLAB:
            self.sidebar.set_mode(self.sidebar.FLIGHTLAB)
        if not nav.select_vehicle(name):
            return
        self._sync_workspace()

    def _show_optimize(self) -> None:
        """The Optimize workbench: its own project tree, editor and output dock, so the scene's list, inspector,
        charts and timeline hide."""
        self._ensure_optimize_workspace()
        self._set_playing(False)
        self._compare_shown = True
        self._set_scene_chrome(False)
        self.left_stack.hide()
        self.workspace_bar.set_panel_enabled("left", False)
        self.chart_panel.hide()
        self.timeline_bar.hide()
        self.center_stack.setCurrentIndex(self._optimize_index)
        self.scene_title_label.setText("Optimize")
        self.scene_subtitle_label.setText("Natural language in; a confirmed problem, a verified run and a replay out")
        self._sync_workspace()

    def _ensure_optimize_workspace(self) -> None:
        """Build the Optimize workbench once, on its first visit or the first Preferences."""
        if self.optimize_workspace is None:
            from PySide6.QtCore import QSettings

            from orbitopt.viz.workbench.page import WorkbenchPage

            self.optimize_workspace = WorkbenchPage(settings=QSettings("orbitopt", "Mission Control"),
                                                    preferences=self.preferences)
            if self.optimize_workspace.session is not None:
                self.optimize_workspace.settings_page.applied.connect(self._sync_research_connection)
            self.optimize_host.layout().addWidget(self.optimize_workspace)

    def _leave_optimize(self) -> None:
        """Back from the Optimize page to the 3D view (the list returns with it, see _on_center_page)."""
        if self.center_stack.currentWidget() is self.optimize_host:
            self._show_view()

    def _show_environment(self) -> None:
        """The Environment Comparison page: its own columns over the scene (see _show_optimize)."""
        if self.environment_workspace is None:
            from PySide6.QtCore import QSettings

            from orbitopt.viz.envcompare.workspace import EnvironmentWorkspace

            self.environment_workspace = EnvironmentWorkspace(settings=QSettings("orbitopt", "Mission Control"))
            self.environment_host.layout().addWidget(self.environment_workspace)
        self._set_playing(False)
        self._compare_shown = True
        self._set_scene_chrome(False)
        self.left_stack.hide()
        self.workspace_bar.set_panel_enabled("left", False)
        self.chart_panel.hide()
        self.timeline_bar.hide()
        self.center_stack.setCurrentIndex(self._environment_index)
        self.scene_title_label.setText("Environment Comparison")
        self.scene_subtitle_label.setText("Two force-model stacks on one orbit; budgets, divergence, eclipse "
                                          "and eclipse-free time, sealed and replayable")
        self._sync_workspace()

    def _leave_environment(self) -> None:
        """Back from the Environment Comparison page to the 3D view."""
        if self.center_stack.currentWidget() is self.environment_host:
            self._show_view()

    def _show_multibody(self) -> None:
        """The Multi-body Science Workspace: its own two columns, which hide the scene
        as Optimize does (see _show_optimize)."""
        if self.multibody_workspace is None:
            from PySide6.QtCore import QSettings

            from orbitopt.viz.multibody.workspace import MultiBodyWorkspace

            self.multibody_workspace = MultiBodyWorkspace(
                settings=QSettings("orbitopt", "Mission Control"))
            self.multibody_host.layout().addWidget(self.multibody_workspace)
        self._set_playing(False)
        self._compare_shown = True
        self._set_scene_chrome(False)
        self.left_stack.hide()
        self.workspace_bar.set_panel_enabled("left", False)
        self.chart_panel.hide()
        self.timeline_bar.hide()
        self.center_stack.setCurrentIndex(self._multibody_index)
        self.scene_title_label.setText("Multi-body Science")
        self.scene_subtitle_label.setText("A CR3BP system in; a sealed, replayable study: "
                                          "trajectory, Hill regions, orbit family, Poincare section")
        self._sync_workspace()

    def _leave_multibody(self) -> None:
        """Back from the Multi-body Science page to the 3D view."""
        if self.center_stack.currentWidget() is self.multibody_host:
            self._show_view()

    def _on_center_page(self, index: int) -> None:
        """Every way off the Optimize page (workspace bar, palette, a run or vehicle picked) restores the list."""
        if (index not in (self._optimize_index, self._environment_index, self._multibody_index)
                and self.left_stack.isHidden()):
            self.left_stack.show()
            self.workspace_bar.set_panel_enabled("left", True)

    def _set_scene_chrome(self, on: bool) -> None:
        """The scene's inspector and view controls mean nothing on a Flight Lab
        page (Vehicles, Compare); hide them there and bring them back with
        the 3D view."""
        for widget in (self.right_stack, self.view_strip, self._view_controls_widget, self.plot_area):
            widget.setVisible(on)
        self.workspace_bar.set_panel_enabled("right", on)

    def _on_flight_nav_page(self, page: str) -> None:
        """The Runs / Vehicles switch of the Flight Lab list."""
        if page == self.flightlab_nav.RUNS:
            self._show_view()
            return
        name = self.flightlab_nav.current_vehicle()
        if name is not None:
            self._show_vehicle(name)
        elif self.flightlab_nav.vehicle_list.count():
            self.flightlab_nav.vehicle_list.setCurrentRow(0)   # emits vehicle_activated

    def _show_vehicle(self, name: str) -> None:
        """The read-only Vehicle page for a catalog vehicle. With a run
        selected in Runs, its declared timings and masses are set beside what
        that run flew."""
        if self._loading:
            return
        from orbitopt.flightlab.contract import read_run
        from orbitopt.flightlab.vehicle_view import file_sha256, flown_overlay, load_vehicle_view

        self._set_playing(False)
        try:
            view = load_vehicle_view(name)
        except Exception as exc:  # noqa: BLE001 -- a bad vehicle file must not take the window down
            self.statusBar().showMessage(f"Cannot read vehicle {name}: {exc}")
            return
        overlay, label, match = [], None, None
        run_dir = self.flightlab_nav.current_path()
        if run_dir is not None:
            try:
                run = read_run(run_dir)
                overlay = flown_overlay(view, run)
                item = self.flightlab_nav.run_list.currentItem()
                label = item.text() if item is not None else run_dir.name
                match = bool(view.source_path) and run.vehicle_sha256 == file_sha256(view.source_path)
            except Exception as exc:  # noqa: BLE001
                overlay, label, match = [], None, None
                self.statusBar().showMessage(f"Declared values only: cannot read run {run_dir.name}: {exc}")
        self.vehicle_page.set_vehicle(view, overlay, label, match)
        self._compare_shown = True
        self._flight_page_index = self._vehicle_index
        self._set_scene_chrome(False)
        self.center_stack.setCurrentIndex(self._vehicle_index)
        self.chart_panel.hide()
        self.timeline_bar.hide()
        self.scene_title_label.setText(f"Vehicle · {view.name}")
        self.scene_subtitle_label.setText("Read-only: what the vehicle file declares")
        self._sync_workspace()

    def _show_view(self):
        """Leave the comparison / vehicle page for the 3D view (no-op when already there)."""
        if not self._compare_shown:
            return
        self._compare_shown = False
        self._set_scene_chrome(True)
        if self.center_stack.currentWidget() in (self.flightlab_compare, self.vehicle_page, self.optimize_host,
                                                self.environment_host, self.multibody_host):
            self.center_stack.setCurrentIndex(0)
        self.chart_panel.setVisible(self.chart_panel.count() > 0)
        self.timeline_bar.setVisible((self.state.scene or {}).get("timeline") is not None)
        scene = self.state.scene or {}
        if scene:
            self.scene_title_label.setText(scene.get("title", ""))
            self.scene_subtitle_label.setText(display_subtitle(scene))
        self._sync_workspace()

    def _begin_switch(self, message: str):
        self._loading = True
        self._load_start_ts = time.perf_counter()
        self.load_status_badge.set_state("loading", "LOADING")
        self.sidebar.set_busy(True)
        self.flightlab_nav.set_busy(True)
        # No wait cursor: on macOS 27 (PySide6 6.11 / VTK 9.6) setting any
        # cursor on a window that contains the pyvistaqt QtInteractor
        # segfaults -- QApplication.setOverrideCursor and widget.setCursor
        # alike -- and the first mission load runs from __init__, so the app
        # crashed on launch. The spinner overlay + LOADING badge + disabled
        # mission list already signal the busy state.
        self._show_loading(message)
        self.statusBar().showMessage(message)

    def _end_switch(self):
        self._hide_loading()
        self.sidebar.set_busy(False)
        self.flightlab_nav.set_busy(False)
        self._loading = False
        self.statusBar().showMessage("Ready")

    def _show_loading(self, message: str):
        self._loading_label.setText(message)
        self._spinner.start()
        self.center_stack.setCurrentIndex(1)

    def _hide_loading(self):
        self._spinner.stop()
        if self._compare_shown:
            self.center_stack.setCurrentIndex(self._flight_page_index)
            return
        self.center_stack.setCurrentIndex(0)
        # The scene was built while the view was hidden, so SceneRenderer.load's
        # reset_camera() fit the camera to a stale/zero viewport (most visibly
        # on the very first load, when the view had never been shown). Re-fit on
        # the next event-loop turn, once the show/resize events have given the
        # view its real size -- the "iso" orientation load() set is preserved.
        QTimer.singleShot(0, self._refit_camera)

    def _refit_camera(self):
        if self.state.scene is None:
            return
        # A Bodies click may already have framed a target between showing
        # the view and this queued callback. Never replace that choice with
        # the scene's default vessel (or reset its camera zoom).
        if self.state.selected_body_id is not None:
            return
        self.plotter.reset_camera()
        view = self.state.scene.get("initialView") or {}
        focus = view.get("focusBodyId")
        if focus and self.state.body(focus) is not None:
            # The scene asks to open focused on a body (KSP's map view opens
            # on the vessel). Its faceLockBodyId only frames the first view
            # (that body behind the focus); face lock itself stays off until
            # picked in the view controls.
            behind = view.get("faceLockBodyId")
            # Lines near a moving planet are readable only from that planet. Any other body is ignored here.
            self.state.set_frame(behind)
            self._focus_on(focus, frame_behind=behind if self.state.body(behind) is not None else None,
                           distance=view.get("distance"))
        else:
            self.plotter.render()

    # ---------------------------------------------------------- KSP focus
    def _focus_targets(self) -> list[str]:
        """Tab order: spacecraft first, then natural bodies, then ground sites
        -- the way KSP's map view cycles vessels before planets."""
        order = {"spacecraft": 0, "site": 2}
        bodies = (self.state.scene or {}).get("bodies", [])
        return [b["id"] for b in sorted(bodies, key=lambda b: order.get(b.get("kind"), 1))]

    def _cycle_focus(self, direction: int):
        targets = self._focus_targets()
        if not targets:
            return
        current = self.state.selected_body_id
        i = targets.index(current) if current in targets else -1
        target = targets[(i + direction) % len(targets)]
        ref = altitude_reference(self.state.scene)
        body = self.state.body(target)
        # A spacecraft around a planet: frame it with the planet behind, so
        # the camera looks down at the ship with the planet as the backdrop.
        # Framed once, not locked: face lock is only on when picked.
        behind = ref.body_id if ref is not None and body.get("kind") == "spacecraft" else None
        self._focus_on(target, frame_behind=behind)

    def _focus_distance(self, body_id: str) -> float:
        """A camera distance that frames ``body_id``: a few radii for a body
        drawn as a sphere, a fixed close-up for a spacecraft over a planet,
        else a small fraction of its distance from the scene's center."""
        body = self.state.body(body_id)
        if body.get("radius") and body.get("kind") not in ("spacecraft", "site"):
            return 4.0 * float(body["radius"])
        r = _norm3(self.renderer.body_display_position(body_id, self.state.time))
        if altitude_reference(self.state.scene) is not None:
            return max(1500.0, 0.25 * r)
        return max(0.02 * r, 1e-6)

    def _focus_on(self, body_id: str, lock_body_id: str | None = None, distance: float | None = None,
                  frame_behind: str | None = None):
        """Select, track and frame ``body_id``. ``lock_body_id`` turns face
        lock on (that body kept behind the focus while tracking);
        ``frame_behind`` only orients this first view that way and leaves
        face lock off."""
        self._lock_reference_body_id = lock_body_id
        self._select_lock_combo(lock_body_id)
        self._select_body(body_id)
        if not self._tracking:
            self._set_tracking(True)
        self.renderer.track_body(body_id, self.state.time, reference_body_id=lock_body_id or frame_behind,
                                 render=False)
        self.renderer.zoom_to_body(body_id, self.state.time,
                                   distance_km=float(distance) if distance else self._focus_distance(body_id))
        self._focus_zoomed = False
        self._pre_focus_camera = None
        self.statusBar().showMessage(f"Focus: {self.state.body(body_id)['name']} — Tab / ⇧Tab to cycle")

    def _select_lock_combo(self, body_id: str | None):
        index = self.lock_combo.findData(body_id)
        self.lock_combo.blockSignals(True)
        self.lock_combo.setCurrentIndex(max(index, 0))
        self.lock_combo.blockSignals(False)

    def _finish_cached(self, scene: dict, key: str):
        # try/finally: if applying the scene raises (e.g. a malformed cached
        # scene dict), _end_switch must still run -- otherwise self._loading
        # stays True forever and the mission list / open-file button stay
        # disabled, requiring an app restart to recover.
        try:
            self._apply_scene(scene)
            self.sidebar.set_status(key, SUCCESS)
        finally:
            self._end_switch()

    def _start_backend_probe(self):
        """Runs BackendProbeWorker once, at startup, on its own QThread --
        same reasoning as _start_loading below, just for a much smaller job.
        The badge shows "…" (see _build_compute_status) until this reports
        back."""
        thread = QThread(self)
        worker = BackendProbeWorker()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_backend_probed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        # Same "keep a Python-side owner alive" reasoning as _load_thread/
        # _load_worker -- cleared in _on_backend_probed once the result lands.
        self._backend_probe_thread = thread
        self._backend_probe_worker = worker
        thread.start()

    def _on_backend_probed(self, gpu_available: bool):
        self._backend_probe_thread = None
        self._backend_probe_worker = None
        if self._closing:
            return
        if gpu_available:
            self.backend_badge.set_state("verified", "GPU")
        else:
            self.backend_badge.set_state("idle", "CPU")

    def _start_loading(self, key: str, label: str | None = None):
        """Runs self._loaders[name]() on a background QThread instead of
        the UI thread -- compute_and_export_mission() alone is ~10s of
        Lambert-solve + differential-correction + tudatpy propagation, and
        running that inline (as an earlier version of this app did) froze
        the whole window -- no repaints, no input, Windows marks it "Not
        Responding" -- for the entire computation. The sidebar stays
        disabled for the same reason _on_mission_activated is guarded:
        re-entering this while a load is already in flight would leak a
        second thread/worker pair.

        The loading page (with its spinner) is shown for the whole switch --
        it animates during this background compute, then holds while the
        finished scene is applied on the main thread.
        """
        label = label if label is not None else key
        self._ensure_3d_services()
        self._begin_switch(f"Computing {label}…")

        thread = QThread(self)
        worker = SceneLoader(key, self._loaders[key], self._compute_pool)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        # QueuedConnection explicitly, not AutoConnection -- see the comment
        # on SceneLoader.finished/failed for why this matters here.
        worker.finished.connect(self._on_scene_loaded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_scene_load_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_load_thread_finished)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        # Keep references alive for the thread's lifetime -- PySide doesn't
        # keep a Python-side owner of these alive on its own, and a
        # garbage-collected QThread/QObject mid-run is a crash, not a
        # graceful cancellation.
        self._load_thread = thread
        self._load_worker = worker
        thread.start()

    def _check_source(self):
        """Offer a reload once the code on disk is not the code the compute
        worker runs."""
        if self._source_changed:
            return
        changed = self._source_watch.changed_files()
        if changed:
            self._source_changed = True
            self._source_changed_files = tuple(changed)
            shown = ", ".join(changed[:4]) + (f" and {len(changed) - 4} more" if len(changed) > 4 else "")
            self._source_change_text = f"Edited: {shown}."
            self._update_reload_button()

    def _gui_source_changed(self) -> bool:
        """Whether the edit touched this process's own GUI code (``viz/``).

        The compute worker imports that too, but a worker restart alone never
        picks up new GUI code -- only a fresh process does."""
        return any(path.startswith("viz/") for path in self._source_changed_files)

    def _update_reload_button(self):
        """One button, three reasons: GUI code edited (restart the app), other
        code edited (reload the worker) or a shipped precomputed scene made by
        older code (recompute)."""
        stale = self._active_key in self._stale_keys
        if self._source_changed and self._gui_source_changed():
            self.reload_button.setText("Code changed · Restart app")
            self.reload_button.setToolTip(f"{self._source_change_text}\nRestart (⌘R / Ctrl+R) restarts the whole "
                                          "app with the new code -- GUI and compute worker alike.")
        elif self._source_changed:
            self.reload_button.setText("Code changed · Reload")
            self.reload_button.setToolTip(f"{self._source_change_text}\nReload (⌘R / Ctrl+R) restarts the compute "
                                          "worker with the new code and recomputes this mission.")
        elif stale:
            self.reload_button.setText("Precomputed by older code · Recompute")
            self.reload_button.setToolTip("This is the scene shipped with orbitopt, computed by a different version "
                                          "of the code. Recompute (⌘R / Ctrl+R) runs your code -- for some missions "
                                          "that takes minutes.")
        self.reload_button.setVisible(self._source_changed or stale)

    def _restart_app(self):
        """Restart the whole app with the code on disk (GUI and worker alike).

        ``closeEvent`` does the teardown, then re-execs the entry point this
        process was started with; in-memory state does not survive, which is
        the point -- nothing in the GUI still holds the old code."""
        if self._loading or self._restart_pending:
            return
        self._restart_pending = True
        self.close()

    def _reload_mission(self):
        """Pick up edited code. ``viz/`` (GUI) edits restart the whole app --
        a worker restart never picks up new GUI code; other edits get a fresh
        compute worker (the new code), every in-memory scene dropped (all
        computed by the old code) and the current mission recomputed. The
        disk cache is keyed on the source, so it misses by itself."""
        if self._source_changed and self._gui_source_changed():
            self._restart_app()
            return
        if self._loading:
            return
        self._source_watch.accept()
        self._source_changed = False
        mission_id = self._mission_ids.get(self._active_key) if self._active_key is not None else None
        if self._active_key in self._stale_keys and mission_id is not None:
            # Skip its shipped scene from now on (the worker reads this at
            # load time; it is spawned after this point, so it inherits it).
            from orbitopt.scenes.scene_cache import ENV_RECOMPUTE

            ids = {x for x in os.environ.get(ENV_RECOMPUTE, "").split(",") if x}
            os.environ[ENV_RECOMPUTE] = ",".join(sorted(ids | {mission_id}))
            self._stale_keys.discard(self._active_key)
        self.reload_button.setVisible(False)
        self._compute_pool.restart()
        self._scene_cache.clear()
        if self._active_key is not None and self._active_key in self._loaders:
            self._start_loading(self._active_key, self._active_label)

    def _on_load_thread_finished(self):
        self._end_switch()
        self._load_thread = None
        self._load_worker = None

    def _on_scene_loaded(self, name: str, scene: dict):
        if self._closing:
            # A finished signal that was already queued (posted to this
            # thread's event queue) by the time closeEvent disconnected it
            # still gets delivered once the event loop resumes -- Qt doesn't
            # retroactively cancel an already-posted call. This flag is the
            # real guard against touching self.plotter/self.renderer after
            # closeEvent has closed them; the disconnect there is just hygiene.
            return
        from orbitopt.scenes.scene_cache import pop_shipped_marker

        if pop_shipped_marker(scene) is not None:
            self._stale_keys.add(name)
        else:
            self._stale_keys.discard(name)
        self._update_reload_button()
        self._scene_cache[name] = scene
        # Applied while the loading page is still up (plotter hidden); the swap
        # back to the view happens in _on_load_thread_finished -> _end_switch.
        self._apply_scene(scene)
        self.sidebar.set_status(name, SUCCESS)

    def _on_scene_load_failed(self, name: str, error_msg: str):
        if self._closing:
            return
        self.load_status_badge.set_state("failed", "FAILED")
        self.sidebar.set_status(name, DANGER)
        QMessageBox.critical(self, f"Failed to load {name}", error_msg)
        self.statusBar().showMessage("Ready")

    def _verify_offer_note(self) -> str | None:
        """The Verification tab's "not verified by default -- run it" note for
        the active mission, or None (no offer: not such a built-in, or it was
        already re-run with verification on)."""
        key = self._active_key
        mission_id = self._mission_ids.get(key) if key is not None else None
        if mission_id is None or key in self._verified_keys:
            return None
        return verification_off_note(mission_id)

    def _run_high_fidelity_verification(self):
        """One-click entry from the Verification tab: re-run the active
        built-in mission with high-fidelity verification enabled, replacing
        its sidebar entry's scene with the verified one."""
        key = self._active_key
        mission_id = self._mission_ids.get(key) if key is not None else None
        loader = high_fidelity_loader(mission_id) if mission_id is not None else None
        if self._loading or loader is None:
            return
        self._set_playing(False)
        self._loaders[key] = loader
        self._verified_keys.add(key)
        self._scene_cache.pop(key, None)
        self._start_loading(key, f"{self._active_label or key} with high-fidelity verification")

    def _apply_scene(self, scene: dict):
        verify_offer = self._verify_offer_note()
        self.verification_panel.set_verify_offer(verify_offer)
        self.renderer.load(scene)

        # Camera state belongs to the old scene's bodies: stop tracking so we
        # never chase a body id that no longer exists, drop the face-lock, and
        # forget the M-key "pre-focus" camera (it framed bodies that are gone).
        # (renderer.load already cleared the measure line via plotter.clear.)
        if self._tracking:
            self._set_tracking(False)
        self._lock_reference_body_id = None
        self._focus_zoomed = False
        self._pre_focus_camera = None
        self._rebuild_lock_combo(scene)

        # Precompute the maneuver-arrow display scale: physical delta-v (m/s) is
        # invisible next to orbit radii (km), so arrows are drawn at a fraction of
        # the burn-site radius (_maneuver_base_len), lengthened in proportion to
        # |delta-v|. That fraction is only the *wide-view cap*, though -- when the
        # camera is dollied in on the spacecraft during a burn, set_maneuver_vector
        # clamps it down to a fraction of the camera distance so the arrow doesn't
        # swamp the very body it's drawn from. The arrow only appears while the
        # scrubber is within that burn's window (state.maneuver_windows), so it flashes past each
        # maneuver instead of hanging on screen the whole time.
        timeline = scene.get("timeline")
        events = timeline.get("events", []) if timeline else []
        vectors = [e["vector"] for e in events if "vector" in e]
        if vectors:
            self._maneuver_max_dv = max(_norm3(v["deltaV"]) for v in vectors) or 1.0
            self._maneuver_base_len = 0.22 * max(_norm3(v["position"]) for v in vectors)
        else:
            self._maneuver_max_dv, self._maneuver_base_len = 1.0, 0.0
        self._maneuver_windows = maneuver_windows(events, timeline_span(timeline)) if timeline else {}
        self.renderer.clear_maneuver_vector()

        self.scene_title_label.setText(scene["title"])
        self.scene_subtitle_label.setText(display_subtitle(scene))
        badge = verification_badge_state(scene)
        self.verification_badge.setVisible(badge is not None)
        if badge is not None:
            state, text, tooltip = badge
            self.verification_badge.set_state(state, text)
            if verify_offer and not scene.get("verification"):
                tooltip = ("NOT VERIFIED: high-fidelity verification is off by default for this mission. "
                           "Click to open the Verification tab and run it.")
            self.verification_badge.setToolTip(tooltip)

        # Resets time + selection and lets the timeline bar and the inspector
        # rebuild themselves for the new scene.
        self.state.set_scene(scene)
        self._refresh_selection_badge()
        self._apply_candidate_highlight(render=False)
        self._refresh_view()

        # Set last, after everything above has succeeded -- these two are the
        # "this load fully worked" signal for the title bar (this badge) and
        # the mission-list row (set by the caller right after this returns,
        # see _on_scene_loaded/_finish_cached). Setting READY any earlier let
        # the badge announce success before the scene was actually usable: a
        # KeyError/etc. anywhere above would leave it stuck on READY while the
        # mission's list marker never left NEUTRAL.
        self._sync_flight_panels(scene)
        self.load_status_badge.set_state("ready", "READY")
        self.load_time_metric.set_value(f"{time.perf_counter() - self._load_start_ts:.1f}")

    def _rebuild_lock_combo(self, scene: dict):
        self.lock_combo.blockSignals(True)
        self.lock_combo.clear()
        self.lock_combo.addItem("None", None)
        for body in scene["bodies"]:
            self.lock_combo.addItem(body["name"], body["id"])
        self.lock_combo.setCurrentIndex(0)
        self.lock_combo.blockSignals(False)

    # ------------------------------------------------------- Scene refresh
    def _refresh_view(self, dt: float | None = None):
        """Bring the 3D view and the inspector's distances up to state.time.
        Every mutation below skips its own render and the view renders once
        at the end: separate renders per call made per-frame cost noisy
        enough to read as playback jitter/stutter."""
        distances = self.renderer.set_time(self.state.time, render=False)
        self._update_flight_labels()
        t = self.state.time
        self.inspector.set_distances(distances, {bid: self.renderer.body_world_position(bid, t)
                                                 for bid in self.inspector.altitude_body_ids()})
        self._update_maneuver_arrow()
        self._update_tracking(dt=dt, render=False)
        self._update_measure(render=False)
        self.plotter.render()

    def _resize_maneuver_arrow(self):
        if self.state.scene is not None and self.state.events:
            self._update_maneuver_arrow()
            self.plotter.render()

    def _update_flight_labels(self):
        scene = self.state.scene
        if scene is None or not self.labels_action.isChecked():
            self.renderer.set_flight_labels({}, self.state.time)
            return
        t = self.state.time
        texts = {
            body_id: label_text(scene, body_id, t,
                                lambda tt, bid=body_id: self.renderer.body_world_position(bid, tt),
                                self._maneuver_windows)
            for body_id in labelled_bodies(scene)
        }
        self.renderer.set_flight_labels(texts, t)

    def _update_maneuver_arrow(self):
        """Draw a maneuver's delta-v vector only while the scrubber is close (in
        time) to that burn -- the nearest one, within its own window (see
        state.maneuver_windows) -- so the
        arrow flashes past each maneuver rather than hanging on the whole time."""
        maneuver, nearest_dt = nearest_maneuver(self.state.events, self.state.time)
        if (maneuver is not None and self._maneuver_base_len > 0.0
                and nearest_dt <= self._maneuver_windows.get(id(maneuver), 0.0)):
            vec = maneuver["vector"]
            magnitude_fraction = _norm3(vec["deltaV"]) / self._maneuver_max_dv
            self.renderer.set_maneuver_vector(
                vec["position"], vec["deltaV"], self._maneuver_base_len, magnitude_fraction,
                t=maneuver.get("time"))
        else:
            self.renderer.clear_maneuver_vector()

    def _on_time_changed(self, _t: float):
        if self._tick_dt is not None:
            # A playback tick: already paced by the 33 ms timer, so refresh
            # now and pass dt through for camera-tracking smoothing.
            self._refresh_view(dt=self._tick_dt)
            return
        # Throttled: state.time is always up to date (anything reading it
        # right after a scrub sees the new time), but the 3D refresh + render
        # runs at most once per SCRUB_MIN_INTERVAL_MS. The first change of a
        # burst applies immediately (leading edge, so a single click or
        # keyboard step has no added latency); the rest coalesce into one
        # trailing refresh at the latest time, so the final frame always
        # matches where the drag stopped.
        if self._scrub_timer.isActive():
            return
        elapsed_ms = time.monotonic() * 1000.0 - self._last_scrub_render_ms
        if elapsed_ms >= SCRUB_MIN_INTERVAL_MS:
            self._apply_scrub()
        else:
            self._scrub_timer.start(max(1, int(SCRUB_MIN_INTERVAL_MS - elapsed_ms)))

    def _apply_scrub(self):
        if self.state.timeline is None:
            return
        self._last_scrub_render_ms = time.monotonic() * 1000.0
        self._refresh_view()

    def _on_frame_changed(self, body_id: str | None):
        """Re-center the 3D view on ``body_id`` and frame its neighborhood
        (or, back in the scene's own frame, fit the whole scene). The M-key
        "zoom back out" camera was saved in the old frame's coordinates, so it
        is dropped."""
        self._focus_zoomed = False
        self._pre_focus_camera = None
        self.renderer.set_frame(body_id, render=False)
        if body_id is None:
            self.plotter.reset_camera()
        else:
            self.renderer.frame_camera_on_origin(self.renderer.local_extent(self.state.time))
        self._refresh_view()
        name = self.state.body(body_id)["name"] if body_id else "the scene's own frame"
        self.statusBar().showMessage(f"View centered on {name}")

    def _show_verification_tab(self):
        if self.right_stack.currentIndex() != 0:
            self._toggle_info_panel()  # expand the collapsed right column first
        self.right_tabs.setCurrentWidget(self.verification_panel)

    def _apply_candidate_highlight(self, render: bool = True):
        if self._plotter is None:
            return
        self._renderer.highlight_candidate(
            self.state.candidate_id, show_all=self.candidate_panel.show_all_box.isChecked(), render=render,
        )

    def _refresh_selection_badge(self):
        badge = selection_badge_state(self.state.scene, self.state.candidate())
        self.selection_badge.setVisible(badge is not None)
        if badge is not None:
            state, text, tooltip = badge
            self.selection_badge.set_state(state, text)
            self.selection_badge.setToolTip(tooltip)

    def _on_candidate_changed(self, _candidate_id):
        self._apply_candidate_highlight()
        self._refresh_selection_badge()
        cand = self.state.candidate()
        if cand is not None:
            self.statusBar().showMessage(
                f"{cand['label']} highlighted"
                + ("" if cand.get("exported") else " — screening arc only; verification shows the exported trajectory")
                + ("" if self.state.frame_body_id is None or self.renderer.candidate_in_frame(cand["id"])
                   else " — no ephemeris for this frame at its dates; its arc shows in the scene's own frame")
            )

    # ------------------------------------------------------- Event seeking
    def _seek_to_event(self, event: dict):
        """Jump to a maneuver's time AND auto-frame its burn -- zoom the camera
        in on the spacecraft at that instant, so clicking a maneuver row takes
        you right up to the burn (and its delta-v arrow) instead of only
        moving the clock. An event with no burn vector (e.g. the terminal
        "insertion" marker) just seeks. The zoom is to an absolute distance
        (see EVENT_ZOOM_ARROW_MULTIPLE) so clicking rows in succession lands
        on the same framing each time rather than diving in further on every
        click."""
        sc_id = self.state.primary_spacecraft_id()
        zoom = sc_id is not None and "vector" in event and self._maneuver_base_len > 0.0
        # Remember the pre-zoom framing so the M-key focus toggle can zoom back
        # out to it -- the same contract _focus_selected sets up for its zoom.
        if zoom:
            cam = self.plotter.camera
            pre_camera = (tuple(cam.position), tuple(cam.focal_point), tuple(cam.up))
        self.state.set_time(event.get("time", 0.0))
        if not zoom:
            return
        self.state.select_body(sc_id)
        self.renderer.zoom_to_body(
            sc_id, self.state.time,
            distance_km=self._maneuver_base_len * EVENT_ZOOM_ARROW_MULTIPLE,
        )
        self._pre_focus_camera = pre_camera
        self._focus_zoomed = True
        self.statusBar().showMessage(f"▸ {event.get('label', 'maneuver')} — framed the burn")

    def _seek_relative_event(self, direction: int):
        """Shift+Right / Shift+Left: jump to the next/previous mission event
        relative to the current time -- distinct from the "most recent event
        at or before now" lookup the readouts use, which only ever looks
        backward."""
        target = adjacent_event(self.state.events, self.state.time, direction)
        if target is not None:
            self._seek_to_event(target)

    # -------------------------------------------------------------- Timing
    def _step_time(self, direction: float):
        """Nudge the current time one step forward/back: 1% of the visible
        timeline, so the step gets finer as the timeline zooms in."""
        timeline = self.state.timeline
        if not timeline:
            return
        self._set_playing(False)
        self.state.set_time(self.state.time + direction * (self.timeline_bar.step_size() or 0.01 * timeline_span(timeline)))

    def _restart_timeline(self):
        timeline = self.state.timeline
        if not timeline:
            return
        self._set_playing(False)
        self.state.set_time(timeline["min"])

    def _toggle_play(self, direction: int = 1):
        """Space plays forward, Shift+Space backwards; the key of the
        direction already playing pauses, the other one turns around."""
        timeline = self.state.timeline
        if not timeline:
            return
        if self._playing and direction == self._play_direction:
            self._set_playing(False)
            return
        # From the end it can only go back, from the start only forward: start
        # over from the other end rather than doing nothing.
        if direction > 0 and self.state.time >= timeline["max"]:
            self.state.set_time(timeline["min"])
        elif direction < 0 and self.state.time <= timeline["min"]:
            self.state.set_time(timeline["max"])
        self._play_direction = 1 if direction > 0 else -1
        self._set_playing(True)

    def _set_playing(self, playing: bool):
        self._playing = playing
        self.timeline_bar.set_playing(playing, self._play_direction)
        if playing:
            self._last_tick_ms = None
            self._timer.start()
        else:
            self._timer.stop()
            # Drop any leftover "eased" auto-slow display.
            self.timeline_bar.show_effective_speed(self.timeline_bar.warp)

    def _on_auto_slow_toggled(self, on: bool):
        if not self._playing:
            self.timeline_bar.show_effective_speed(self.timeline_bar.warp)
        self.statusBar().showMessage("Auto-slow near events: on" if on else "Auto-slow near events: off")

    def _effective_speed(self, timeline: dict) -> float:
        """The chosen time warp (simulated seconds per real second), eased
        down near events when auto-slow is on (see state.eased_speed)."""
        warp = self.timeline_bar.warp
        if not self.timeline_bar.auto_slow_enabled:
            return warp
        return eased_speed(
            warp, self.state.events, self.state.time, timeline_span(timeline),
            EVENT_SLOWDOWN_WINDOW_FRACTION, EVENT_SLOWDOWN_TARGET_WARP,
        )

    def _on_tick(self):
        now_ms = time.monotonic() * 1000.0
        if self._last_tick_ms is None:
            self._last_tick_ms = now_ms
            return
        dt = (now_ms - self._last_tick_ms) / 1000.0
        self._last_tick_ms = now_ms
        # Cap dt so a single stalled frame (GC pause, texture/mesh rebuild,
        # window drag) can't advance sim time by one big visible jump -- the
        # timer's nominal interval is 33ms, so anything past ~3x that is
        # treated as a hitch to smooth over rather than catch up on exactly.
        dt = min(dt, 0.1)

        timeline = self.state.timeline
        if not timeline:
            self._set_playing(False)
            return

        effective_speed = self._effective_speed(timeline)
        self.timeline_bar.show_effective_speed(effective_speed)
        # Warp is in simulated seconds per real second; the timeline counts
        # in its own unit (days for every orbitopt exporter).
        unit_s = timeline_unit_seconds(timeline.get("unitLabel"))
        step = self._play_direction * dt * effective_speed / unit_s
        new_time = min(timeline["max"], max(timeline["min"], self.state.time + step))
        self._tick_dt = dt
        try:
            self.state.set_time(new_time)
        finally:
            self._tick_dt = None
        if new_time >= timeline["max"] or new_time <= timeline["min"]:
            self._set_playing(False)

    def _on_rotation_tick(self):
        if self._plotter is None or self._is_home():
            return
        now_ms = time.monotonic() * 1000.0
        if self._last_rotation_tick_ms is None:
            self._last_rotation_tick_ms = now_ms
            return
        dt = (now_ms - self._last_rotation_tick_ms) / 1000.0
        self._last_rotation_tick_ms = now_ms

        if self.state.scene is not None:
            self._renderer.advance_rotation(dt * ROTATION_SIM_HOURS_PER_REAL_SECOND)

    def _on_tile_tick(self):
        if self._plotter is None or self._is_home() or self._loading or self._renderer.scene is None:
            return
        if self._renderer.update_tiles():
            self._plotter.render()
        # Arrived tiles are built a few per tick (tile_layer._BUILD_BUDGET_S):
        # poll fast until they are all up, then back to the idle rate.
        self._tile_timer.setInterval(40 if self._renderer.tiles.pending else 200)

    def _on_imagery_toggled(self, on: bool):
        if self._renderer is not None:
            self._renderer.tiles.set_enabled(on)
            self._on_tile_tick()

    def closeEvent(self, event):  # noqa: N802 -- Qt override signature
        """Tear down cleanly on quit (incl. Cmd+Q). The embedded VTK render
        window has to release its native OpenGL context *before* Qt destroys the
        widget under it -- otherwise VTK finalizes a context Qt has already torn
        down and prints errors on the way out (the same reason tests call
        plotter.close() before window.close()). Also stop the animation timer and
        any in-flight scene-loading thread so nothing fires mid-teardown."""
        if not self.research_page.script_page.confirm_replace():
            self._restart_pending = False
            event.ignore()
            return
        self._set_playing(False)
        if self.optimize_workspace is not None:
            self.optimize_workspace.shutdown()   # cancels a running optimization and waits for its thread
        if self.environment_workspace is not None:
            self.environment_workspace.shutdown()  # and for an environment comparison in flight
        if self.multibody_workspace is not None:
            self.multibody_workspace.shutdown()  # and for a multi-body study still running
        self._timer.stop()
        self._scrub_timer.stop()
        self._rotation_timer.stop()
        self._tile_timer.stop()
        self._source_timer.stop()
        self._activity_timer.stop()
        self.research_page.shutdown()   # the runs it started go on
        if self._renderer is not None:
            self._renderer.tiles.shutdown()
        self._spinner.stop()  # the spinner has its own QTimer, independent of self._timer
        if self._plotter is not None:
            self._plotter._resize_settle_timer.stop()  # so it can't fire post-teardown
        # Set *before* touching the load thread, unconditionally -- not just on
        # a wait() timeout. disconnect() below is best-effort hygiene, not the
        # real guard: SceneLoader.run() emits finished/failed as its very last
        # statement, so a fast-finishing load can have that call already queued
        # to this thread's event loop before we ever get to disconnect it, and
        # Qt does not retroactively cancel an already-posted queued call. This
        # flag is what _on_scene_loaded/_on_scene_load_failed actually check to
        # refuse to touch self.plotter/self.renderer once we're closing.
        self._closing = True
        thread = self._load_thread
        worker = self._load_worker
        if thread is not None:
            if worker is not None:
                for signal, slot in (
                    (worker.finished, self._on_scene_loaded),
                    (worker.failed, self._on_scene_load_failed),
                ):
                    try:
                        signal.disconnect(slot)
                    except (RuntimeError, TypeError):
                        pass
            # Kill the compute process first: the loader thread is blocked in
            # future.result() and unblocks as soon as the worker is gone.
            self._compute_pool.terminate()
            thread.quit()
            # Scene loading (e.g. compute_and_export_mission) can take ~10s --
            # give it generous room to finish before tearing down the plotter
            # below. Bounded, not indefinite: self._closing above already
            # makes proceeding safe even if the thread is still running, so a
            # genuinely hung loader can't block quit forever.
            if not thread.wait(2000) and not thread.wait(15000):
                print(
                    "orbitopt: scene-loading thread still running ~17s after "
                    "quit was requested; not waiting further.",
                    file=sys.stderr,
                )
        probe_thread = self._backend_probe_thread
        probe_worker = self._backend_probe_worker
        if probe_thread is not None:
            if probe_worker is not None:
                try:
                    probe_worker.finished.disconnect(self._on_backend_probed)
                except (RuntimeError, TypeError):
                    pass
            probe_thread.quit()
            probe_thread.wait(1000)  # a device-count query, never ~10s of compute like scene loads
        if self.tutorial_banner.active_id is not None:
            self.tutorial_banner.close_tutorial()
        self._compute_pool.terminate()  # idle worker process, if any
        if self._plotter is not None:
            try:
                self._plotter.close()
            except Exception:  # noqa: BLE001 -- best-effort teardown, never block quit
                pass
        super().closeEvent(event)
        if self._restart_pending:
            # Teardown is done; replace this process with a fresh one running
            # the edited code. argv[0] is the entry point (the `orbitopt`
            # console script or `python -m orbitopt`), so re-exec it as-is.
            try:
                os.execv(sys.argv[0], sys.argv)
            except OSError:
                pass  # fall through to the normal quit


def _load_dotenv_for_llm(path=".env"):
    """Read ``./.env`` into the environment so the Optimization Studio finds its ``LLM_*`` settings.

    A variable already set in the environment wins, a missing file is not an error, and a malformed file is
    ignored (the Studio then reports the missing provider itself). Nothing read is printed.
    """
    from orbitopt.llm_env import load_env_file

    try:
        if Path(path).is_file():
            load_env_file(path)
    except (OSError, ValueError):
        pass


def main():
    # No-op except in a frozen Windows build (PyInstaller etc.), where the
    # spawned compute worker re-runs this executable and must not open a
    # second window.
    import multiprocessing

    multiprocessing.freeze_support()
    _load_dotenv_for_llm()
    app = QApplication(sys.argv)
    from orbitopt.viz.theme import load_bundled_fonts

    load_bundled_fonts()
    # App-level icon drives the macOS Dock tile / taskbar entry; the window
    # inherits it for its title bar too.
    app.setWindowIcon(app_icon())
    set_macos_dock_icon()   # full-resolution Dock tile (Qt's own conversion is soft)
    window = MissionControlWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
