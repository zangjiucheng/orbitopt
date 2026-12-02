"""SpaceX / Launch-Control styled Landing Page for OrbitOpt.

Pure PySide6 (zero PyVista / VTK / NumPy imports), so the desktop app opens in
under a second directly onto an animated orbital telemetry backdrop and three
modular workspace portals:

1. **Mission Control** — 3D trajectory viewer + direct quick-launch pills for
   every registered built-in or plugin mission.
2. **Flight Lab** — Runs (3D replay), Vehicles (catalog), and Compare.
3. **Optimization Studio** — Optimize project workbench, Robust studio, and
   Preferences.

The background orbital diagram is painted with ``QPainter`` and smoothly adapts
to whichever portal card the pointer hovers (orbital transfer, ascent/RTLS
recovery, or Pareto optimization landscape). Its animation timer runs only
while the page is visible, consuming zero CPU once the user enters a workspace.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.icon import render_logo_mark
from orbitopt.viz.theme import (
    BG_VOID,
    DANGER,
    FONT_MONO,
    HAIRLINE,
    INFO,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    PANEL,
    PANEL_RAISED,
    SUCCESS,
    SURFACE_HOVER,
    resolve_family,
)
from orbitopt.viz.workspace_nav import COMPARE, MISSIONS, OPTIMIZE, ROBUST, RUNS, VEHICLES

__all__ = ["LandingPage", "short_mission_label"]

_MODES = ("overview", "missions", "flightlab", "optimize")

# Deterministic star coordinates (normalized 0..1, brightness 0..1, twinkle phase)
_STARS: tuple[tuple[float, float, float, float], ...] = tuple(
    (
        ((i * 73 + 19) % 997) / 997.0,
        ((i * 151 + 47) % 991) / 991.0,
        0.18 + 0.55 * (((i * 37 + 11) % 29) / 29.0),
        (i * 1.13) % (2.0 * math.pi),
    )
    for i in range(68)
)


def short_mission_label(mission_id: str, title: str) -> str:
    """Compact pill label for a registered mission (full title goes in tooltip)."""
    known = {
        "solar-system": "Solar System",
        "artemis2": "Artemis II",
        "goes": "GOES GTO→GEO",
        "mars": "Mars Transfer",
        "starship-flight-15": "Starship F15",
    }
    if mission_id in known:
        return known[mission_id]
    head = title.split("—", 1)[0].strip()
    return head if len(head) <= 22 else f"{head[:20]}…"


def _landing_stylesheet() -> str:
    """Scoped dark SpaceX-chrome styling for the Landing Page controls."""
    return f"""
    QScrollArea#landingScroll {{
        background: transparent;
        border: none;
    }}
    QWidget#landingScrollContent {{
        background: transparent;
    }}
    QLabel#landingEyebrow {{
        color: {INK_MUTED};
        font-family: {FONT_MONO};
        font-size: 10px;
        letter-spacing: 2.0px;
        background: transparent;
    }}
    QLabel#landingWordmark {{
        color: {INK_PRIMARY};
        font-size: 32px;
        font-weight: 700;
        letter-spacing: 6px;
        background: transparent;
    }}
    QLabel#landingTagline {{
        color: {INK_SECONDARY};
        font-size: 13px;
        background: transparent;
    }}
    QLabel#landingMetricPill {{
        color: {INK_SECONDARY};
        background: rgba(16, 16, 16, 210);
        border: 1px solid {HAIRLINE};
        padding: 4px 10px;
        font-family: {FONT_MONO};
        font-size: 10px;
        letter-spacing: 1.2px;
    }}
    QPushButton#landingHeroAction {{
        background: rgba(14, 14, 14, 220);
        color: {INK_PRIMARY};
        border: 1px solid {HAIRLINE};
        padding: 8px 14px;
        font-family: {FONT_MONO};
        font-size: 11px;
        letter-spacing: 0.6px;
    }}
    QPushButton#landingHeroAction:hover {{
        background: {SURFACE_HOVER};
        border-color: {INK_PRIMARY};
    }}
    QFrame#portalCard {{
        background: rgba(10, 10, 10, 224);
        border: 1px solid #242424;
    }}
    QFrame#portalCard[hovered="true"] {{
        background: rgba(18, 18, 18, 240);
        border: 1px solid #555555;
    }}
    QLabel#portalIndex {{
        color: {INK_MUTED};
        font-family: {FONT_MONO};
        font-size: 10px;
        letter-spacing: 1.6px;
        background: transparent;
    }}
    QLabel#portalTag {{
        color: {INK_MUTED};
        font-family: {FONT_MONO};
        font-size: 9px;
        letter-spacing: 1.2px;
        border: 1px solid #262626;
        background: rgba(20, 20, 20, 200);
        padding: 2px 6px;
    }}
    QLabel#portalTitle {{
        color: {INK_PRIMARY};
        font-size: 20px;
        font-weight: 700;
        letter-spacing: 0.6px;
        background: transparent;
    }}
    QLabel#portalDesc {{
        color: {INK_SECONDARY};
        font-size: 12px;
        background: transparent;
    }}
    QLabel#portalSubHeader {{
        color: {INK_MUTED};
        font-family: {FONT_MONO};
        font-size: 9px;
        letter-spacing: 1.5px;
        background: transparent;
    }}
    QPushButton#missionChip {{
        background: rgba(20, 20, 20, 220);
        color: {INK_SECONDARY};
        border: 1px solid #2a2a2a;
        padding: 5px 9px;
        font-family: {FONT_MONO};
        font-size: 10px;
        text-align: left;
    }}
    QPushButton#missionChip:hover {{
        background: {SURFACE_HOVER};
        color: {INK_PRIMARY};
        border-color: {INFO};
    }}
    QPushButton#subEntryBtn {{
        background: rgba(18, 18, 18, 215);
        color: {INK_PRIMARY};
        border: 1px solid #242424;
        padding: 0px;
        min-height: 36px;
    }}
    QPushButton#subEntryBtn:hover {{
        background: {SURFACE_HOVER};
        border-color: {INK_SECONDARY};
    }}
    QLabel#subEntryTitle {{
        color: {INK_PRIMARY};
        font-size: 12px;
        font-weight: 600;
        background: transparent;
    }}
    QLabel#subEntryDetail {{
        color: {INK_MUTED};
        font-size: 11px;
        background: transparent;
    }}
    QLabel#subEntryArrow {{
        color: {INK_MUTED};
        font-family: {FONT_MONO};
        font-size: 11px;
        background: transparent;
    }}
    QPushButton#portalEnterBtn {{
        background: {PANEL_RAISED};
        color: {INK_PRIMARY};
        border: 1px solid {HAIRLINE};
        padding: 9px 12px;
        font-family: {FONT_MONO};
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1.0px;
        text-align: left;
    }}
    QPushButton#portalEnterBtn:hover {{
        background: {INK_PRIMARY};
        color: {BG_VOID};
        border-color: {INK_PRIMARY};
    }}
    QLabel#landingFooterHint {{
        color: {INK_MUTED};
        font-family: {FONT_MONO};
        font-size: 10px;
        letter-spacing: 0.6px;
        background: transparent;
    }}
    QLabel#engineBadge {{
        color: {INK_SECONDARY};
        background: rgba(14, 14, 14, 220);
        border: 1px solid {HAIRLINE};
        padding: 3px 9px;
        font-family: {FONT_MONO};
        font-size: 10px;
        letter-spacing: 1.2px;
    }}
    QLabel#engineBadge[ready="true"] {{
        color: {SUCCESS};
        border-color: {SUCCESS};
    }}
    """


class _AccentBar(QWidget):
    """Thin 2px top indicator strip on each portal card that lights up on hover."""

    def __init__(self, accent_hex: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._color = QColor(accent_hex)
        self._active = False
        self.setFixedHeight(2)

    def set_active(self, active: bool) -> None:
        if self._active != active:
            self._active = active
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt)
        p = QPainter(self)
        p.setPen(Qt.NoPen)
        if self._active:
            grad = QLinearGradient(0, 0, self.width(), 0)
            c = QColor(self._color)
            grad.setColorAt(0.0, c)
            c_mid = QColor(self._color)
            c_mid.setAlpha(180)
            grad.setColorAt(0.65, c_mid)
            c_end = QColor(self._color)
            c_end.setAlpha(0)
            grad.setColorAt(1.0, c_end)
            p.fillRect(self.rect(), grad)
        else:
            p.fillRect(self.rect(), QColor(34, 34, 34))
        p.end()


class _PortalCard(QFrame):
    """One flagship portal card on the Landing Page."""

    hovered_changed = Signal(str, bool)

    def __init__(
        self,
        mode: str,
        index_label: str,
        tag_label: str,
        title: str,
        description: str,
        accent_hex: str,
        enter_label: str,
        on_enter,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._mode = mode
        self.setObjectName("portalCard")
        self.setProperty("hovered", False)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumWidth(280)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._accent_bar = _AccentBar(accent_hex, self)
        outer.addWidget(self._accent_bar)

        body = QVBoxLayout()
        body.setContentsMargins(20, 18, 20, 18)
        body.setSpacing(10)
        outer.addLayout(body, 1)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        idx = QLabel(index_label)
        idx.setObjectName("portalIndex")
        top_row.addWidget(idx)
        top_row.addStretch(1)
        tag = QLabel(tag_label)
        tag.setObjectName("portalTag")
        top_row.addWidget(tag)
        body.addLayout(top_row)

        title_lbl = QLabel(title)
        title_lbl.setObjectName("portalTitle")
        body.addWidget(title_lbl)

        desc_lbl = QLabel(description)
        desc_lbl.setObjectName("portalDesc")
        desc_lbl.setWordWrap(True)
        body.addWidget(desc_lbl)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("background: #1c1c1c; max-height: 1px; border: none;")
        body.addWidget(sep)

        self.sub_container = QVBoxLayout()
        self.sub_container.setContentsMargins(0, 2, 0, 2)
        self.sub_container.setSpacing(6)
        body.addLayout(self.sub_container)

        body.addStretch(1)

        self.enter_button = QPushButton(enter_label)
        self.enter_button.setObjectName("portalEnterBtn")
        self.enter_button.setCursor(Qt.PointingHandCursor)
        self.enter_button.clicked.connect(on_enter)
        body.addWidget(self.enter_button)

    def _set_hovered(self, hovered: bool) -> None:
        if bool(self.property("hovered")) == hovered:
            return
        self.setProperty("hovered", hovered)
        self._accent_bar.set_active(hovered)
        self.style().unpolish(self)
        self.style().polish(self)
        self.hovered_changed.emit(self._mode, hovered)

    def enterEvent(self, event: QEvent) -> None:  # noqa: N802 (Qt)
        self._set_hovered(True)
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:  # noqa: N802 (Qt)
        self._set_hovered(False)
        super().leaveEvent(event)


class LandingPage(QWidget):
    """Animated, pure-Qt home hub shown on startup before loading 3D/VTK."""

    workspace_requested = Signal(str)
    mission_requested = Signal(int)
    open_file_requested = Signal()
    palette_requested = Signal()
    preferences_requested = Signal()

    def __init__(self, parent: QWidget | None = None, *, animated: bool = True):
        super().__init__(parent)
        self.setObjectName("landingPage")
        self.setAttribute(Qt.WA_StyledBackground, False)
        self.setStyleSheet(_landing_stylesheet())

        self._animated = animated
        self._t0 = time.monotonic()
        self._phase = 0.0
        self._active_mode = "overview"
        self._mode_weights: dict[str, float] = {m: (1.0 if m == "overview" else 0.0) for m in _MODES}
        self._logo_dpr = 0.0
        self._mono_family = resolve_family(FONT_MONO)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)  # ~30 fps, crisp & negligible CPU
        self._anim_timer.timeout.connect(self._on_anim_tick)

        self.mission_buttons: list[QPushButton] = []
        self.portal_buttons: dict[str, QPushButton] = {}
        self.sub_buttons: dict[str, QPushButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setObjectName("landingScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)

        content = QWidget()
        content.setObjectName("landingScrollContent")
        content.setAttribute(Qt.WA_TranslucentBackground, True)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(36, 26, 36, 20)
        content_layout.setSpacing(0)

        # Centered responsive container (up to 1220 px wide, fills viewport cleanly)
        center_wrap = QWidget()
        center_wrap.setAttribute(Qt.WA_TranslucentBackground, True)
        center_wrap.setMaximumWidth(1220)
        center_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        col = QVBoxLayout(center_wrap)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(20)

        # ── Top telemetry eyebrow strip ────────────────────────────────
        eyebrow_row = QHBoxLayout()
        eyebrow_row.setSpacing(10)
        eyebrow = QLabel("ORBITOPT  //  TRAJECTORY · FLIGHT LAB · OPTIMIZATION")
        eyebrow.setObjectName("landingEyebrow")
        eyebrow_row.addWidget(eyebrow)
        eyebrow_row.addStretch(1)
        self._missions_pill = QLabel("— MISSIONS")
        self._missions_pill.setObjectName("landingMetricPill")
        self._runs_pill = QLabel("— RUNS")
        self._runs_pill.setObjectName("landingMetricPill")
        self._vehicles_pill = QLabel("— VEHICLES")
        self._vehicles_pill.setObjectName("landingMetricPill")
        for pill in (self._missions_pill, self._runs_pill, self._vehicles_pill):
            eyebrow_row.addWidget(pill)
        col.addLayout(eyebrow_row)

        # ── Hero header ────────────────────────────────────────────────
        hero_row = QHBoxLayout()
        hero_row.setSpacing(18)

        self._hero_logo = QLabel()
        self._hero_logo.setFixedSize(46, 46)
        self._hero_logo.setAlignment(Qt.AlignCenter)
        self._paint_hero_logo()
        hero_row.addWidget(self._hero_logo, 0, Qt.AlignVCenter)

        hero_text = QVBoxLayout()
        hero_text.setSpacing(4)
        wordmark = QLabel("ORBITOPT")
        wordmark.setObjectName("landingWordmark")
        hero_text.addWidget(wordmark)
        tagline = QLabel(
            "Optimize orbital trajectories, replay launch & booster recovery flights, "
            "and verify designs under uncertainty."
        )
        tagline.setObjectName("landingTagline")
        tagline.setWordWrap(True)
        hero_text.addWidget(tagline)
        hero_row.addLayout(hero_text, 1)

        hero_actions = QHBoxLayout()
        hero_actions.setSpacing(8)
        self.search_button = QPushButton("SEARCH   ⌘K")
        self.search_button.setObjectName("landingHeroAction")
        self.search_button.setCursor(Qt.PointingHandCursor)
        self.search_button.setToolTip("Open the command palette (Ctrl/Cmd+K)")
        self.search_button.clicked.connect(self.palette_requested)
        hero_actions.addWidget(self.search_button)

        self.open_scene_button = QPushButton("OPEN SCENE…")
        self.open_scene_button.setObjectName("landingHeroAction")
        self.open_scene_button.setCursor(Qt.PointingHandCursor)
        self.open_scene_button.setToolTip("Open a SceneData JSON file in the 3D viewer")
        self.open_scene_button.clicked.connect(self.open_file_requested)
        hero_actions.addWidget(self.open_scene_button)
        hero_row.addLayout(hero_actions)
        col.addLayout(hero_row)

        col.addSpacing(8)

        # ── 3 Flagship Portal Cards ────────────────────────────────────
        cards_row = QHBoxLayout()
        cards_row.setSpacing(16)

        # Card 1: Mission Control (3D)
        self._missions_card = _PortalCard(
            mode="missions",
            index_label="01 // 3D MISSIONS",
            tag_label="VTK ON DEMAND",
            title="Mission Control",
            description=(
                "Interactive 3D orbital scenes, time-warp scrubber, maneuver vectors, "
                "linked porkchop/distance plots, and TudatPy verification."
            ),
            accent_hex=INFO,
            enter_label="ENTER MISSION CONTROL   →",
            on_enter=lambda _checked=False: self.workspace_requested.emit(MISSIONS),
        )
        self._missions_card.hovered_changed.connect(self._on_card_hovered)
        self.portal_buttons[MISSIONS] = self._missions_card.enter_button

        m_hdr = QLabel("QUICK LAUNCH MISSION")
        m_hdr.setObjectName("portalSubHeader")
        self._missions_card.sub_container.addWidget(m_hdr)

        self._mission_grid_host = QWidget()
        self._mission_grid_host.setAttribute(Qt.WA_TranslucentBackground, True)
        self._mission_grid = QGridLayout(self._mission_grid_host)
        self._mission_grid.setContentsMargins(0, 2, 0, 0)
        self._mission_grid.setHorizontalSpacing(6)
        self._mission_grid.setVerticalSpacing(6)
        self._missions_card.sub_container.addWidget(self._mission_grid_host)
        cards_row.addWidget(self._missions_card, 1)

        # Card 2: Flight Lab (Runs · Vehicles · Compare)
        self._flightlab_card = _PortalCard(
            mode="flightlab",
            index_label="02 // FLIGHT LAB",
            tag_label="ASCENT · RECOVERY",
            title="Flight Lab",
            description=(
                "Replay launch and booster recovery simulations, inspect catalog vehicle "
                "specifications, and compare two flights side by side."
            ),
            accent_hex=DANGER,
            enter_label="OPEN FLIGHT LAB   →",
            on_enter=lambda _checked=False: self.workspace_requested.emit(RUNS),
        )
        self._flightlab_card.hovered_changed.connect(self._on_card_hovered)
        self.portal_buttons[RUNS] = self._flightlab_card.enter_button

        f_hdr = QLabel("WORKSPACES")
        f_hdr.setObjectName("portalSubHeader")
        self._flightlab_card.sub_container.addWidget(f_hdr)
        for key, label, detail in (
            (RUNS, "Runs", "3D replay & telemetry"),
            (VEHICLES, "Vehicles", "Catalog & flight overlay"),
            (COMPARE, "Compare", "Two runs side by side"),
        ):
            btn = self._make_sub_entry_button(
                label, detail, lambda _checked=False, k=key: self.workspace_requested.emit(k)
            )
            self.sub_buttons[key] = btn
            self._flightlab_card.sub_container.addWidget(btn)
        cards_row.addWidget(self._flightlab_card, 1)

        # Card 3: Optimization Studio (Optimize · Robust · Preferences)
        self._optimize_card = _PortalCard(
            mode="optimize",
            index_label="03 // WORKBENCH",
            tag_label="IR · SOLVERS · UQ",
            title="Optimization Studio",
            description=(
                "Turn natural language into confirmed IR problems, run verified solver "
                "sequences, and compare deterministic vs robust designs."
            ),
            accent_hex=SUCCESS,
            enter_label="OPEN WORKBENCH   →",
            on_enter=lambda _checked=False: self.workspace_requested.emit(OPTIMIZE),
        )
        self._optimize_card.hovered_changed.connect(self._on_card_hovered)
        self.portal_buttons[OPTIMIZE] = self._optimize_card.enter_button

        o_hdr = QLabel("WORKSPACES & SETUP")
        o_hdr.setObjectName("portalSubHeader")
        self._optimize_card.sub_container.addWidget(o_hdr)
        for key, label, detail, handler in (
            (OPTIMIZE, "Optimize", "Project tree & solver runs",
             lambda _checked=False: self.workspace_requested.emit(OPTIMIZE)),
            (ROBUST, "Robust", "Uncertainty & risk studio",
             lambda _checked=False: self.workspace_requested.emit(ROBUST)),
            ("preferences", "Preferences", "Model & planner settings",
             lambda _checked=False: self.preferences_requested.emit()),
        ):
            btn = self._make_sub_entry_button(label, detail, handler)
            self.sub_buttons[key] = btn
            self._optimize_card.sub_container.addWidget(btn)
        cards_row.addWidget(self._optimize_card, 1)

        col.addLayout(cards_row)
        col.addStretch(1)

        # ── Bottom telemetry bar ───────────────────────────────────────
        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 12, 0, 0)
        footer_hint = QLabel("⌘K Command Palette   ·   ⌘1–6 Workspaces   ·   ⌘0 Home   ·   ⌘, Preferences   ·   F1 Shortcuts")
        footer_hint.setObjectName("landingFooterHint")
        footer_row.addWidget(footer_hint)
        footer_row.addStretch(1)
        self.engine_badge = QLabel("3D ENGINE · STANDBY")
        self.engine_badge.setObjectName("engineBadge")
        self.engine_badge.setProperty("ready", False)
        self.engine_badge.setToolTip(
            "PyVista/VTK stays unloaded until you open a 3D mission or flight run"
        )
        footer_row.addWidget(self.engine_badge)
        col.addLayout(footer_row)

        # Center horizontally while letting center_wrap expand to its full max width
        align_row = QHBoxLayout()
        align_row.setContentsMargins(0, 0, 0, 0)
        align_row.addStretch(1)
        align_row.addWidget(center_wrap, 100)
        align_row.addStretch(1)

        content_layout.addStretch(1)
        content_layout.addLayout(align_row)
        content_layout.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

    def _make_sub_entry_button(self, label: str, detail: str, handler) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName("subEntryBtn")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(f"{label} — {detail}")
        row = QHBoxLayout(btn)
        row.setContentsMargins(11, 7, 10, 7)
        row.setSpacing(8)
        title_lbl = QLabel(label)
        title_lbl.setObjectName("subEntryTitle")
        title_lbl.setAttribute(Qt.WA_TransparentForMouseEvents)
        detail_lbl = QLabel(detail)
        detail_lbl.setObjectName("subEntryDetail")
        detail_lbl.setAttribute(Qt.WA_TransparentForMouseEvents)
        arrow_lbl = QLabel("→")
        arrow_lbl.setObjectName("subEntryArrow")
        arrow_lbl.setAttribute(Qt.WA_TransparentForMouseEvents)
        row.addWidget(title_lbl)
        row.addWidget(detail_lbl, 1)
        row.addWidget(arrow_lbl)
        btn.clicked.connect(handler)
        return btn

    def set_missions(self, missions: Sequence[tuple[str, str]]) -> None:
        """Populate Mission Control's quick-launch mission chips."""
        while self._mission_grid.count():
            item = self._mission_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.mission_buttons.clear()
        for row_idx, (mission_id, title) in enumerate(missions):
            btn = QPushButton(f"▸  {short_mission_label(mission_id, title)}")
            btn.setObjectName("missionChip")
            btn.setToolTip(f"Launch {title}")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, idx=row_idx: self.mission_requested.emit(idx))
            self._mission_grid.addWidget(btn, row_idx // 2, row_idx % 2)
            self.mission_buttons.append(btn)
        self._missions_pill.setText(f"{len(missions)} MISSIONS")

    def set_counts(self, *, missions: int | None = None, runs: int | None = None,
                   vehicles: int | None = None) -> None:
        if missions is not None:
            self._missions_pill.setText(f"{missions} {'MISSION' if missions == 1 else 'MISSIONS'}")
        if runs is not None:
            self._runs_pill.setText(f"{runs} {'RUN' if runs == 1 else 'RUNS'}")
        if vehicles is not None:
            self._vehicles_pill.setText(f"{vehicles} {'VEHICLE' if vehicles == 1 else 'VEHICLES'}")

    def set_engine_ready(self, ready: bool) -> None:
        self.engine_badge.setText("3D ENGINE · READY" if ready else "3D ENGINE · STANDBY")
        self.engine_badge.setProperty("ready", bool(ready))
        self.engine_badge.style().unpolish(self.engine_badge)
        self.engine_badge.style().polish(self.engine_badge)

    def _on_card_hovered(self, mode: str, hovered: bool) -> None:
        if hovered:
            self._active_mode = mode
        elif self._active_mode == mode:
            self._active_mode = "overview"
        if not self._animated:
            for key in _MODES:
                self._mode_weights[key] = 1.0 if key == self._active_mode else 0.0
            self.update()

    def _paint_hero_logo(self) -> None:
        screen = self.screen()
        dpr = max(2.0, float(screen.devicePixelRatio()) if screen is not None else 2.0)
        if dpr != self._logo_dpr:
            self._logo_dpr = dpr
            self._hero_logo.setPixmap(render_logo_mark(42, INK_PRIMARY, dpr))

    def showEvent(self, event) -> None:  # noqa: N802 (Qt)
        super().showEvent(event)
        self._paint_hero_logo()
        if self._animated and not self._anim_timer.isActive():
            self._anim_timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt)
        if self._anim_timer.isActive():
            self._anim_timer.stop()
        super().hideEvent(event)

    def _on_anim_tick(self) -> None:
        self._phase = time.monotonic() - self._t0
        # Smooth cross-fade across visual modes (~220 ms)
        rate = 0.16
        for key in _MODES:
            target = 1.0 if key == self._active_mode else 0.0
            cur = self._mode_weights[key]
            self._mode_weights[key] = cur + (target - cur) * rate
        self.update()

    # ------------------------------------------------------- Vector backdrop
    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        if w <= 1 or h <= 1:
            p.end()
            return

        # 1. Pure void black base with subtle top-right atmospheric radial glow
        p.fillRect(self.rect(), QColor(BG_VOID))
        cx, cy = w * 0.72, h * 0.34
        halo = QRadialGradient(cx, cy, max(w, h) * 0.52)
        halo.setColorAt(0.0, QColor(24, 34, 48, 72))
        halo.setColorAt(0.45, QColor(12, 16, 22, 34))
        halo.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(self.rect(), halo)

        # 2. Subtle telemetry grid & perimeter ticks
        self._paint_grid(p, w, h)

        # 3. Deterministic low-contrast starfield
        self._paint_stars(p, w, h)

        # 4. Mode-reactive orbital geometry
        t = self._phase
        w_over = self._mode_weights["overview"]
        w_miss = self._mode_weights["missions"]
        w_flt = self._mode_weights["flightlab"]
        w_opt = self._mode_weights["optimize"]

        if w_over + w_miss > 0.01:
            self._paint_orbital_diagram(p, w, h, t, alpha=min(1.0, w_over + w_miss), highlight=w_miss)
        if w_flt > 0.01:
            self._paint_flight_arc(p, w, h, t, alpha=w_flt)
        if w_opt > 0.01:
            self._paint_pareto_field(p, w, h, t, alpha=w_opt)

        p.end()

    def _paint_grid(self, p: QPainter, w: float, h: float) -> None:
        step = 72.0
        p.setPen(QPen(QColor(255, 255, 255, 11), 1.0))
        x = step
        while x < w:
            p.drawLine(QPointF(x, 0), QPointF(x, h))
            x += step
        y = step
        while y < h:
            p.drawLine(QPointF(0, y), QPointF(w, y))
            y += step

        # Sparse crosshair reticles
        p.setPen(QPen(QColor(255, 255, 255, 26), 1.0))
        ix = 1
        x = step
        while x < w:
            iy = 1
            y = step
            while y < h:
                if (ix + iy) % 3 == 0:
                    p.drawLine(QPointF(x - 3.5, y), QPointF(x + 3.5, y))
                    p.drawLine(QPointF(x, y - 3.5), QPointF(x, y + 3.5))
                y += step
                iy += 1
            x += step
            ix += 1

    def _paint_stars(self, p: QPainter, w: float, h: float) -> None:
        p.setPen(Qt.NoPen)
        t = self._phase
        for nx, ny, bright, phase in _STARS:
            twinkle = 0.72 + 0.28 * math.sin(t * 0.9 + phase)
            alpha = int(255 * bright * twinkle * 0.42)
            p.setBrush(QColor(255, 255, 255, max(12, min(255, alpha))))
            r = 1.15 if bright > 0.55 else 0.85
            p.drawEllipse(QPointF(nx * w, ny * h), r, r)

    def _paint_orbital_diagram(
        self, p: QPainter, w: float, h: float, t: float, *, alpha: float, highlight: float
    ) -> None:
        cx, cy = w * 0.74, h * 0.30
        scale = min(w, h) * 0.44

        p.save()
        p.translate(cx, cy)

        # Faint reference rings (unrotated)
        dash_pen = QPen(QColor(255, 255, 255, int(24 * alpha)), 1.0, Qt.DashLine)
        dash_pen.setDashPattern([4, 7])
        p.setPen(dash_pen)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(0, 0), scale * 0.88, scale * 0.88)

        # Tilted multi-orbit system (matching OrbitOpt icon angle)
        p.rotate(-32.0)

        # Outer dashed orbit
        outer_rx, outer_ry = scale * 1.18, scale * 0.54
        p.setPen(QPen(QColor(255, 255, 255, int((26 + 22 * highlight) * alpha)), 1.0))
        p.drawEllipse(QPointF(0, 0), outer_rx, outer_ry)

        # Mid transfer ellipse (verify blue glow)
        rx, ry = scale * 0.78, scale * 0.34
        blue = QColor(INFO)
        blue.setAlpha(int((68 + 90 * highlight) * alpha))
        p.setPen(QPen(blue, 1.3 + 0.6 * highlight))
        p.drawEllipse(QPointF(0, 0), rx, ry)

        # Inner parking orbit
        in_rx, in_ry = scale * 0.34, scale * 0.16
        p.setPen(QPen(QColor(255, 255, 255, int(44 * alpha)), 1.0))
        p.drawEllipse(QPointF(0, 0), in_rx, in_ry)

        # Central body
        body_r = max(10.0, scale * 0.055)
        body_glow = QRadialGradient(0, 0, body_r * 3.0)
        body_glow.setColorAt(0.0, QColor(255, 255, 255, int(70 * alpha)))
        body_glow.setColorAt(0.45, QColor(166, 200, 255, int(28 * alpha)))
        body_glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(body_glow)
        p.drawEllipse(QPointF(0, 0), body_r * 3.0, body_r * 3.0)
        p.setBrush(QColor(255, 255, 255, int(225 * alpha)))
        p.drawEllipse(QPointF(0, 0), body_r * 0.42, body_r * 0.42)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, int(90 * alpha)), 1.0))
        p.drawEllipse(QPointF(0, 0), body_r, body_r)

        # Animated spacecraft along transfer ellipse + fading trail
        theta = t * 0.34
        trail_steps = 28
        for i in range(trail_steps):
            frac = i / trail_steps
            a0 = theta - frac * 1.15
            a1 = theta - (frac + 1.0 / trail_steps) * 1.15
            seg_c = QColor(INFO)
            seg_c.setAlpha(int((1.0 - frac) ** 1.6 * (165 + 75 * highlight) * alpha))
            p.setPen(QPen(seg_c, 2.0 * (1.0 - 0.55 * frac)))
            p.drawLine(
                QPointF(rx * math.cos(a0), ry * math.sin(a0)),
                QPointF(rx * math.cos(a1), ry * math.sin(a1)),
            )

        sx, sy = rx * math.cos(theta), ry * math.sin(theta)
        sc_glow = QRadialGradient(sx, sy, 14.0)
        sc_glow.setColorAt(0.0, QColor(255, 255, 255, int(220 * alpha)))
        sc_glow.setColorAt(0.35, QColor(166, 200, 255, int(115 * alpha)))
        sc_glow.setColorAt(1.0, QColor(166, 200, 255, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(sc_glow)
        p.drawEllipse(QPointF(sx, sy), 14.0, 14.0)
        p.setBrush(QColor(255, 255, 255, int(255 * alpha)))
        p.drawEllipse(QPointF(sx, sy), 3.1, 3.1)

        # Outer target body
        m_theta = -t * 0.14 + 0.9
        mx, my = outer_rx * math.cos(m_theta), outer_ry * math.sin(m_theta)
        p.setBrush(QColor(255, 255, 255, int((130 + 90 * highlight) * alpha)))
        p.drawEllipse(QPointF(mx, my), 3.4, 3.4)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, int(65 * alpha)), 1.0))
        p.drawEllipse(QPointF(mx, my), 7.5, 7.5)

        # Periapsis burn vector marker (SpaceX burn red)
        burn = QColor(DANGER)
        burn.setAlpha(int((145 + 95 * highlight) * alpha))
        p.setPen(QPen(burn, 1.8))
        p.drawLine(QPointF(rx, 0), QPointF(rx, 26.0))
        p.drawLine(QPointF(rx, 26.0), QPointF(rx - 4.0, 20.0))
        p.drawLine(QPointF(rx, 26.0), QPointF(rx + 4.0, 20.0))
        p.setPen(Qt.NoPen)
        p.setBrush(burn)
        p.drawEllipse(QPointF(rx, 0), 2.8, 2.8)

        # Crisp mono callouts
        font = QFont(self._mono_family or "Monospace", 8)
        p.setFont(font)
        p.setPen(QColor(255, 255, 255, int((85 + 75 * highlight) * alpha)))
        p.drawText(QPointF(rx + 8, 16), "Δv TLI")
        p.setPen(QColor(255, 255, 255, int(65 * alpha)))
        p.drawText(QPointF(-rx - 32, 4), "APO")

        p.restore()

    def _paint_flight_arc(self, p: QPainter, w: float, h: float, t: float, *, alpha: float) -> None:
        """Ascent + stage separation + RTLS booster landing arc for Flight Lab hover."""
        p.save()
        # Curved Earth horizon across bottom-right
        earth_r = max(w, h) * 1.15
        earth_cx, earth_cy = w * 0.62, h + earth_r - h * 0.14
        p.setPen(QPen(QColor(255, 255, 255, int(70 * alpha)), 1.2))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(earth_cx, earth_cy), earth_r, earth_r)

        pad = QPointF(w * 0.36, h * 0.87)
        meco = QPointF(w * 0.62, h * 0.28)
        orbit_pt = QPointF(w * 0.94, h * 0.18)
        lz = QPointF(w * 0.44, h * 0.87)

        # Upper-stage ascent & orbital insertion arc
        ascent = QPainterPath(pad)
        ascent.cubicTo(QPointF(w * 0.40, h * 0.46), QPointF(w * 0.50, h * 0.30), meco)
        p.setPen(QPen(QColor(255, 255, 255, int(170 * alpha)), 1.8))
        p.drawPath(ascent)

        upper = QPainterPath(meco)
        upper.quadTo(QPointF(w * 0.78, h * 0.20), orbit_pt)
        c_blue = QColor(INFO)
        c_blue.setAlpha(int(175 * alpha))
        p.setPen(QPen(c_blue, 1.6))
        p.drawPath(upper)

        # Booster boostback / RTLS return arc
        rtls = QPainterPath(meco)
        rtls.cubicTo(QPointF(w * 0.58, h * 0.16), QPointF(w * 0.46, h * 0.42), lz)
        c_burn = QColor(DANGER)
        c_burn.setAlpha(int(185 * alpha))
        burn_pen = QPen(c_burn, 1.6, Qt.DashLine)
        burn_pen.setDashPattern([5, 5])
        p.setPen(burn_pen)
        p.drawPath(rtls)

        # Animated booster & ship markers
        u = (t * 0.22) % 1.0
        pt_ship = upper.pointAtPercent(u)
        pt_boost = rtls.pointAtPercent(u)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, int(235 * alpha)))
        p.drawEllipse(pt_ship, 3.2, 3.2)
        p.setBrush(c_burn)
        p.drawEllipse(pt_boost, 3.2, 3.2)

        # LZ-1 target reticle (verified green)
        c_ok = QColor(SUCCESS)
        c_ok.setAlpha(int(210 * alpha))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(c_ok, 1.4))
        p.drawEllipse(lz, 7.0, 7.0)
        p.drawLine(QPointF(lz.x() - 11, lz.y()), QPointF(lz.x() + 11, lz.y()))

        font = QFont(self._mono_family or "Monospace", 8)
        p.setFont(font)
        p.setPen(QColor(255, 255, 255, int(125 * alpha)))
        p.drawText(QPointF(meco.x() + 8, meco.y() - 6), "MECO / SEP")
        p.setPen(c_ok)
        p.drawText(QPointF(lz.x() + 14, lz.y() + 4), "LZ-1")
        p.restore()

    def _paint_pareto_field(self, p: QPainter, w: float, h: float, t: float, *, alpha: float) -> None:
        """Contour ellipses + Pareto frontier + converging optimum for Optimize hover."""
        p.save()
        cx, cy = w * 0.76, h * 0.28
        p.translate(cx, cy)
        p.rotate(-18.0)

        # Concentric objective contours
        for k in range(1, 6):
            rx, ry = k * 42.0, k * 24.0
            c = QColor(255, 255, 255, int((52 - k * 7) * alpha))
            p.setPen(QPen(c, 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(0, 0), rx, ry)

        # Uncertainty confidence band along Pareto curve
        pareto = QPainterPath(QPointF(-150, -70))
        pareto.cubicTo(QPointF(-85, 18), QPointF(-10, 42), QPointF(145, 58))
        band = QColor(INFO)
        band.setAlpha(int(36 * alpha))
        p.setPen(QPen(band, 16.0, Qt.SolidLine, Qt.RoundCap))
        p.drawPath(pareto)

        c_ok = QColor(SUCCESS)
        c_ok.setAlpha(int(200 * alpha))
        p.setPen(QPen(c_ok, 1.8))
        p.drawPath(pareto)

        # Animated converging candidates
        p.setPen(Qt.NoPen)
        for i in range(9):
            frac = 0.12 + 0.78 * (i / 8.0)
            base = pareto.pointAtPercent(frac)
            jitter = 14.0 * math.sin(t * 1.1 + i * 0.9) * (0.25 + 0.75 * abs(frac - 0.5))
            pt = QPointF(base.x(), base.y() + jitter)
            p.setBrush(QColor(166, 200, 255, int(150 * alpha)))
            p.drawEllipse(pt, 2.3, 2.3)

        # Verified optimum crosshair
        opt = pareto.pointAtPercent(0.52)
        p.setPen(QPen(c_ok, 1.4))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(opt, 7.5, 7.5)
        p.setBrush(c_ok)
        p.drawEllipse(opt, 2.8, 2.8)
        font = QFont(self._mono_family or "Monospace", 8)
        p.setFont(font)
        p.drawText(QPointF(opt.x() + 12, opt.y() + 4), "PARETO · VERIFIED")
        p.restore()
