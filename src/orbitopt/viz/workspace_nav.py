"""Mission Control's top navigation: the workspace bar and the command palette.

The bar has two entries. *Research* is the home page (evolution runs) and
opens at start. *Advanced* is a menu of the four workspaces, and names the
one that is open. The other pages belong to one of these (``PARENT``) and are
opened from it: a flight, a comparison or a vehicle.

A breadcrumb in the title bar says where you are (``Runs › e505 · recovery``)
and the **command palette** (Ctrl/Cmd+K) jumps to any mission, run, vehicle or
workspace by typing -- the shortcut layer over the visible navigation, never
the only way to get anywhere.

:func:`filter_items` is the palette's matching, Qt-free so it is testable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

__all__ = ["CommandPalette", "HOME", "PARENT", "PaletteItem", "WORKSPACES", "WorkspaceBar", "filter_items"]

HOME = "home"
MISSIONS, RUNS, VEHICLES, COMPARE, OPTIMIZE, ENVIRONMENTS, MULTIBODY = (
    "missions", "runs", "vehicles", "compare", "optimize", "environment", "multibody")
#: (id, label, tooltip), in display order
WORKSPACES = (
    (MISSIONS, "Missions", "Mission scenes in the 3D view"),
    (OPTIMIZE, "Optimize", "Natural language to a verified, replayable optimization run"),
    (ENVIRONMENTS, "Environment", "Two force-model stacks on one orbit: budgets, divergence, eclipse, replay"),
    (MULTIBODY, "Multi-body", "CR3BP propagation, Hill regions, orbit families, Poincare sections"),
)
PARENT = {RUNS: HOME, VEHICLES: HOME, COMPARE: HOME}
"""The pages that are not in the menu, and the page that leads to each."""


@dataclass(frozen=True)
class PaletteItem:
    """One destination of the palette: ``kind`` (``Mission``, ``Run``,
    ``Vehicle``, ``Workspace``), what to show, and what to do."""

    kind: str
    label: str
    detail: str = ""
    action: Callable[[], None] = field(default=lambda: None, compare=False, repr=False)
    path: str = ""


def filter_items(items: Iterable[PaletteItem], query: str, limit: int = 40) -> list[PaletteItem]:
    """The items matching ``query``, best first. Every whitespace-separated
    word must occur (case-insensitively) in the kind, label or detail; a word
    that starts the label, or starts a word of it, ranks higher. An empty query
    keeps the given order."""
    words = query.lower().split()
    scored: list[tuple[float, int, PaletteItem]] = []
    for order, item in enumerate(items):
        label, kind, detail = item.label.lower(), item.kind.lower(), item.detail.lower()
        haystack = f"{kind} {label} {detail} {item.path.lower()}"
        if not all(w in haystack for w in words):
            continue
        score = 0.0
        for w in words:
            if label.startswith(w):
                score += 3.0
            elif any(part.startswith(w) for part in label.replace("·", " ").replace("-", " ").split()):
                score += 2.0
            elif w in label:
                score += 1.0
        scored.append((-score, order, item))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored[:limit]]


class _HomeButton(QFrame):
    """The clickable product mark. A plain frame in the bar's layout (not a
    QPushButton with a nested layout, which Qt does not size from its children:
    the letter-spaced wordmark was clipped on macOS)."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAttribute(Qt.WA_Hover, True)
        self.setFocusPolicy(Qt.TabFocus)

    def click(self) -> None:
        self.clicked.emit()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt)
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt)
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(event)


class _Tab(QPushButton):
    """An entry of the bar. A click asks for the page; only the window, through ``set_workspace``, marks it current."""

    def __init__(self, text: str, tip: str):
        super().__init__(text)
        self.setObjectName("workspaceTab")
        self.setCheckable(True)
        self.setToolTip(tip)
        self.setCursor(Qt.PointingHandCursor)

    def nextCheckState(self) -> None:  # noqa: N802 (Qt)
        pass


class WorkspaceBar(QWidget):
    """The top bar: Research (home), the Advanced menu of workspaces, the palette hint.

    ``entries`` holds one menu action per workspace; its shortcut is Ctrl/Cmd and its number in the menu."""

    home_requested = Signal()
    workspace_changed = Signal(str)
    palette_requested = Signal()
    sidebar_toggle_requested = Signal()
    inspector_toggle_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("workspaceBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(0)
        self.panel_toggles: dict[str, QPushButton] = {}
        self.panel_toggles["left"] = self._panel_toggle(
            "left", "Show / hide the list (Ctrl+B)", self.sidebar_toggle_requested)
        layout.addWidget(self.panel_toggles["left"])
        layout.addSpacing(6)

        # Clicking the product mark goes home too.
        self.home_button = _HomeButton()
        self.home_button.setObjectName("workspaceHome")
        self.home_button.setToolTip("Go to Research (Ctrl/Cmd+0)")
        self.home_button.setCursor(Qt.PointingHandCursor)
        self.home_button.clicked.connect(self.home_requested)
        home_layout = QHBoxLayout(self.home_button)
        home_layout.setContentsMargins(6, 0, 14, 0)
        home_layout.setSpacing(8)
        logo = QLabel()
        logo.setObjectName("workspaceLogo")
        logo.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._logo = logo
        self._logo_dpr = 0.0
        self._paint_logo()
        logo.setFixedSize(28, 28)
        logo.setAlignment(Qt.AlignCenter)
        home_layout.addWidget(logo)
        mark = QLabel("ORBITOPT")
        mark.setObjectName("workspaceMark")
        mark.setAttribute(Qt.WA_TransparentForMouseEvents)
        home_layout.addWidget(mark)
        layout.addWidget(self.home_button)
        layout.addSpacing(18)
        self.research_button = _Tab("RESEARCH", "Evolution runs: start, watch and compare (Ctrl/Cmd+0)")
        self.research_button.clicked.connect(self.home_requested)
        self.advanced_button = _Tab("ADVANCED", "Missions in 3D, optimization, force models and three-body orbits")
        for tab in (self.research_button, self.advanced_button):
            layout.addWidget(tab)
        menu = QMenu(self.advanced_button)
        menu.setToolTipsVisible(True)
        self.entries: dict[str, QAction] = {}
        for number, (key, text, tip) in enumerate(WORKSPACES, start=1):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setToolTip(tip)
            action.setShortcut(QKeySequence(f"Ctrl+{number}"))
            action.triggered.connect(lambda _checked=False, k=key: self._choose(k))
            self.entries[key] = action
        self.addActions(menu.actions())   # so the shortcuts work while the menu is closed
        self.advanced_button.setMenu(menu)
        layout.addStretch(1)
        self.tasks_button = QPushButton("Tasks")
        self.tasks_button.setObjectName("workspaceSearch")
        self.tasks_button.setToolTip("View active tasks and saved results")
        layout.addWidget(self.tasks_button)
        layout.addSpacing(6)
        self.search_button = QPushButton("Search   Ctrl K")
        self.search_button.setObjectName("workspaceSearch")
        self.search_button.setToolTip("Jump to any mission, run, vehicle, workspace or setting (Ctrl/Cmd+K)")
        self.search_button.clicked.connect(self.palette_requested)
        layout.addWidget(self.search_button)
        layout.addSpacing(6)
        self.panel_toggles["right"] = self._panel_toggle(
            "right", "Show / hide the inspector (Ctrl+Shift+B)", self.inspector_toggle_requested)
        layout.addWidget(self.panel_toggles["right"])
        self.setFixedHeight(40)
        self.set_workspace(HOME)

    def _paint_logo(self) -> None:
        """Draw the logo for this screen's pixel ratio (never below 2x: the
        ratio is 1.0 until the bar is on a screen, which left it soft on
        Retina displays)."""
        from orbitopt.viz.icon import render_logo_mark
        from orbitopt.viz.theme import INK_PRIMARY

        screen = self.screen()
        dpr = max(2.0, float(screen.devicePixelRatio()) if screen is not None else 2.0)
        if dpr != self._logo_dpr:
            self._logo_dpr = dpr
            self._logo.setPixmap(render_logo_mark(24, INK_PRIMARY, dpr))

    def showEvent(self, event) -> None:  # noqa: N802 (Qt)
        super().showEvent(event)
        self._paint_logo()
        handle = self.window().windowHandle()
        if handle is not None and not getattr(self, "_screen_hooked", False):
            self._screen_hooked = True
            handle.screenChanged.connect(lambda *_: self._paint_logo())

    def _panel_toggle(self, side: str, tip: str, signal) -> QPushButton:
        from orbitopt.viz import icons

        btn = QPushButton()
        btn.setObjectName("panelToggle")
        btn.setToolTip(tip)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setIconSize(QSize(18, 18))
        btn.setIcon(icons.panel_toggle_icon(side, True))
        btn.setProperty("side", side)
        policy = btn.sizePolicy()
        policy.setRetainSizeWhenHidden(True)   # the product mark must not jump between pages
        btn.setSizePolicy(policy)
        btn.clicked.connect(signal)
        return btn

    def set_panel_open(self, side: str, open_: bool) -> None:
        """Draw the toggle of ``side`` as open (pane filled) or collapsed."""
        from orbitopt.viz import icons

        self.panel_toggles[side].setIcon(icons.panel_toggle_icon(side, open_))
        self.panel_toggles[side].setProperty("open", open_)

    def set_panel_enabled(self, side: str, enabled: bool) -> None:
        self.panel_toggles[side].setEnabled(enabled)

    @property
    def workspace(self) -> str:
        return self._workspace

    def _choose(self, key: str) -> None:
        self.set_workspace(key)   # a click toggled the action; the window corrects this if it stays where it is
        self.workspace_changed.emit(key)

    def set_workspace(self, key: str) -> None:
        """Show ``key`` as current. The window mirrors its own state here, so nothing is emitted."""
        self._workspace = key
        entry = PARENT.get(key, key)
        for name, action in self.entries.items():
            action.setChecked(name == entry)
        self.research_button.setChecked(entry == HOME)
        self.advanced_button.setChecked(entry != HOME)
        for toggle in self.panel_toggles.values():
            toggle.setVisible(key != HOME)   # Research has neither a list nor an inspector to collapse
        label = next((label for name, label, _tip in WORKSPACES if name == entry), "")
        self.advanced_button.setText(f"ADVANCED · {label.upper()}" if label else "ADVANCED")


class CommandPalette(QDialog):
    """A search box over a list of destinations. ``open_with(items)`` shows
    it; Enter (or a double click) runs the chosen item's action and closes."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("commandPalette")
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setModal(True)
        self.resize(560, 380)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.query = QLineEdit()
        self.query.setObjectName("paletteQuery")
        self.query.setPlaceholderText("Find a task, mission, run, vehicle, workspace or setting…")
        self.query.textChanged.connect(self._refilter)
        self.query.installEventFilter(self)
        layout.addWidget(self.query)
        self.results = QListWidget()
        self.results.setObjectName("paletteResults")
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.results.itemActivated.connect(self._activate)
        layout.addWidget(self.results, 1)
        self.hint = QLabel()
        self.hint.setTextFormat(Qt.PlainText)
        self.hint.setObjectName("paletteHint")
        self.hint.setMargin(10)
        layout.addWidget(self.hint)
        self.empty_hint = "No matching commands. Try a different search."
        self.limit = 40
        self._items: list[PaletteItem] = []
        self._shown: list[PaletteItem] = []

    def open_with(self, items: Sequence[PaletteItem]) -> None:
        self._items = list(items)
        self.query.clear()
        self._refilter("")
        if self.parentWidget() is not None:
            top = self.parentWidget().window()
            self.move(top.x() + (top.width() - self.width()) // 2, top.y() + 90)
        self.show()
        self.query.setFocus()

    def update_items(self, items: Sequence[PaletteItem]) -> None:
        """Keep the highlighted destination when a background job changes state or rank."""
        old = self.results.currentRow()
        chosen = self._shown[old] if 0 <= old < len(self._shown) else None
        if self._items == list(items):
            return
        self._items = list(items)
        self._refilter(self.query.text())
        if chosen:
            for i, item in enumerate(self._shown):
                if item == chosen or (chosen.path and item.path == chosen.path):
                    self.results.setCurrentRow(i)
                    break

    def _refilter(self, text: str) -> None:
        self._shown = filter_items(self._items, text, self.limit)
        self.results.clear()
        for item in self._shown:
            row = QListWidgetItem(f"{item.kind.upper():<13} {item.label}"
                                  + (f"   {item.detail}" if item.detail else ""))
            row.setToolTip("\n".join(filter(None, (item.label, item.detail, item.path))))
            self.results.addItem(row)
        if self._shown:
            self.results.setCurrentRow(0)
            self.hint.setText("↑ ↓  Select      Enter  Open      Esc  Close")
        else:
            self.hint.setText("No matches. Try a different search." if text.strip() else self.empty_hint)

    def _activate(self, row_item: QListWidgetItem | None = None) -> None:
        row = self.results.row(row_item) if row_item is not None else self.results.currentRow()
        if 0 <= row < len(self._shown):
            action = self._shown[row].action
            self.close()
            action()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt)
        if obj is self.query and event.type() == QEvent.KeyPress:
            key = event.key()
            if key in (Qt.Key_Down, Qt.Key_Up):
                step = 1 if key == Qt.Key_Down else -1
                row = min(max(self.results.currentRow() + step, 0), max(self.results.count() - 1, 0))
                self.results.setCurrentRow(row)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                self._activate()
                return True
        return super().eventFilter(obj, event)
