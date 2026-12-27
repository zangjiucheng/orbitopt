"""The left side of the Research page: what missions are made of, the missions with their steps, and all other work.

The order is the one of GMAT, which has a tree for resources, one for the mission sequence and one for output. Here
they are three parts of one tree, because each mission on disk has its own sequence. One click shows a node on the
right. Nothing is computed by a click in the tree, except that **3D view** opens the 3D window.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem

from orbitopt.launch.launch_sites import default_launch_sites
from orbitopt.records import (
    ENVIRONMENT,
    FLIGHT,
    MULTIBODY,
    OPTIMIZATION,
    ROBUST,
    Record,
)
from orbitopt.scenes.missions import list_missions
from orbitopt.viz.theme import DANGER, INFO, INK_MUTED, INK_SECONDARY, SUCCESS, WARNING

from .detail import BADGES, score
from .mission import mission_steps
from .orbit_detail import orbit_badge
from .record_detail import outcome_badge
from .runs import Answer, Entry, OrbitLaunch, Run

ENTRY, STEP, ROCKET, SITE, SCENE = "entry", "step", "rocket", "site", "scene"
"""The kinds of node that can be picked. A key is the kind, then the directory, name or id, then the step."""
RESOURCES, MISSIONS, METHOD, OUTPUT = "RESOURCES", "MISSIONS", "METHOD RUNS", "OUTPUT"
FOLDERS = {FLIGHT: "Flights", OPTIMIZATION: "Optimizations", ROBUST: "Robust pairs", MULTIBODY: "Multi-body studies",
           ENVIRONMENT: "Environment comparisons"}
COLOURS = {"ready": SUCCESS, "warning": WARNING, "failed": DANGER, "loading": INFO, "idle": INK_MUTED}


@dataclass(frozen=True)
class Node:
    key: tuple
    label: str
    state: str = ""
    colour: str = INK_MUTED
    tip: str = ""
    children: tuple[Node, ...] = ()
    open: bool = True
    """Whether it shows its children until the person folds it."""
    status: str = ""
    """Keep the status searchable when the displayed value is a score or cost."""


def resources() -> Node:
    from orbitopt.flightlab.vehicle_catalog import catalog_paths

    rockets = tuple(Node((ROCKET, name), name.replace("_", " ")) for name in catalog_paths())
    sites = tuple(Node((SITE, site.id), site.name) for site in default_launch_sites())
    scenes = tuple(Node((SCENE, mission.title), mission.title, tip=mission.title) for mission in list_missions())
    return Node((RESOURCES,), RESOURCES, children=(
        _folder("Rockets", rockets, False), _folder("Launch sites", sites, False),
        _folder("Built-in missions", scenes, False)))


def work(runs: Sequence[Entry]) -> tuple[Node, ...]:
    """The nodes of everything on disk, the newest first in each part."""
    nodes = [Node((MISSIONS,), MISSIONS, children=tuple(
        _entry(run) for run in runs if isinstance(run, (Answer, OrbitLaunch))))]
    nodes.append(Node((METHOD,), METHOD, children=tuple(_entry(run) for run in runs if isinstance(run, Run))))
    records = [run for run in runs if isinstance(run, Record)]
    folders = ((title, tuple(_entry(run) for run in records if run.kind == kind)) for kind, title in FOLDERS.items())
    nodes.append(Node((OUTPUT,), OUTPUT, children=tuple(_folder(title, found) for title, found in folders if found)))
    return tuple(node for node in nodes if node.children)


def _folder(title: str, children: tuple[Node, ...], open_: bool = True) -> Node:
    return Node((title,), title, str(len(children)), children=children, open=open_)


def _entry(run: Entry) -> Node:
    steps: tuple[Node, ...] = ()
    if isinstance(run, Record):
        state, text = outcome_badge(run)
    elif isinstance(run, OrbitLaunch):
        state, text = orbit_badge(run)
    else:
        state, text = BADGES[run.state], run.state.value
        if isinstance(run, Answer) and run.route:
            text = f"{run.route['total_dv_m_s']:,.0f} m/s"
            steps = tuple(Node((STEP, run.directory, step.name), step.name, step.state,
                               DANGER if step.problem else INK_SECONDARY if step.works else INK_MUTED,
                               f"{step.name}: {step.state}")
                          for step in mission_steps(run.record, run.launches["launches"], run.reliability,
                                                    run.arrival))
        elif isinstance(run, Run) and state == "ready" and run.best.get("training") is not None:
            text = score(run.best["training"])
    status = state if isinstance(run, Record) else run.state.value
    return Node((ENTRY, run.directory), run.name, text, COLOURS[state], f"{run.name}\n{run.directory}", steps, False,
                status=status)


class MissionTree(QTreeWidget):
    """``picked`` carries the key of the node that the person chose, also when it was the current one."""

    picked = Signal(tuple)
    no_matches = Signal(bool)

    def __init__(self):
        super().__init__()
        self.setObjectName("missionTree")
        self.setColumnCount(2)
        self.setHeaderHidden(True)
        self.setIndentation(14)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideRight)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.header().setMaximumSectionSize(190)
        self._resources = resources()
        self._drawn: tuple[Node, ...] = ()
        self._items: dict[tuple, QTreeWidgetItem] = {}
        self._folded: dict[tuple, bool] = {}
        self._query = ()
        self._before_filter: dict[tuple, bool] = {}
        self._unfiltered_scroll = 0
        self._pressed_new = False
        self.key: tuple | None = None
        """The key of the current node."""
        self.currentItemChanged.connect(self._moved)
        self.itemClicked.connect(self._clicked)
        self.itemExpanded.connect(self._remember_fold)
        self.itemCollapsed.connect(self._remember_fold)
        self.show_work(())

    def _remember_fold(self, item: QTreeWidgetItem) -> None:
        if not self._query:
            self._folded[item.data(0, Qt.UserRole)] = not item.isExpanded()

    def filter_work(self, text: str) -> None:
        """Reveal matches without navigating, including when a background refresh rebuilds the tree."""
        query = tuple(text.casefold().split())
        if self._query == query:
            return
        if not self._query:
            self._unfiltered_scroll = self.verticalScrollBar().value()
            self._before_filter = {key: item.isExpanded() for key, item in self._items.items() if item.childCount()}
        self._query = query
        self._apply_filter()
        if not query:
            self._before_filter.clear()
        self.verticalScrollBar().setValue(0 if query else self._unfiltered_scroll)

    def _apply_filter(self) -> None:
        def visit(node: Node, path: str) -> bool:
            item = self._items[node.key]
            path += f" {node.label} {node.state} {node.status}".casefold()
            visible = all(word in path for word in self._query)
            matches = sum(visit(child, path) for child in node.children)
            visible = visible or matches > 0
            if len(node.key) == 1 and node.state:
                item.setText(1, f"{matches}/{node.state}" if matches < len(node.children) else node.state)
            item.setHidden(not visible)
            if node.children:
                item.setExpanded(visible if self._query else self._before_filter.get(node.key, node.open))
            return visible

        with QSignalBlocker(self):
            shown = [visit(node, "") for node in self._drawn]
        self.no_matches.emit(not any(shown))

    def show_work(self, runs: Sequence[Entry]) -> None:
        nodes = (self._resources, *work(runs))
        if nodes == self._drawn:
            return
        self._drawn = nodes
        place = self.verticalScrollBar().value()
        self.blockSignals(True)
        self.clear()
        self._items.clear()
        for node in nodes:
            self._draw(node, self.invisibleRootItem())
        self.blockSignals(False)
        self.choose(self.key)
        if self._query:
            self._apply_filter()
        self.verticalScrollBar().setValue(place)

    def _draw(self, node: Node, parent: QTreeWidgetItem) -> None:
        item = self._items[node.key] = QTreeWidgetItem(parent, [node.label, node.state])
        item.setData(0, Qt.UserRole, node.key)
        item.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
        item.setForeground(1, QBrush(QColor(node.colour)))
        item.setToolTip(0, node.tip)
        item.setToolTip(1, node.tip)
        item.setFirstColumnSpanned(not node.state)
        if len(node.key) == 1:
            item.setFlags(Qt.ItemIsEnabled)
        if parent is self.invisibleRootItem():
            font = QFont(item.font(0))
            font.setBold(True)
            font.setPointSizeF(max(font.pointSizeF() - 1, 7))
            item.setFont(0, font)
            item.setForeground(0, QBrush(QColor(INK_MUTED)))
        for child in node.children:
            self._draw(child, item)
        item.setExpanded(not self._folded.get(node.key, not node.open))

    def choose(self, key: tuple | None) -> None:
        """Make ``key`` the current node without picking it. The mission that it belongs to unfolds."""
        item = self._items.get(key)
        self.key = key if item is not None else None
        self.blockSignals(True)
        self.setCurrentItem(item)
        if item is not None:
            if key[0] == ENTRY and key not in self._folded:
                item.setExpanded(True)
            while (item := item.parent()) is not None:
                item.setExpanded(True)
        self.blockSignals(False)

    def pick(self, *key) -> None:
        """What a click on the node ``key`` does."""
        self.choose(key)
        self.picked.emit(key)

    def state(self, *key) -> str:
        """The text beside the node ``key``."""
        return self._items[key].text(1)

    def keys(self, kind: str) -> list[tuple]:
        return [key for key in self._items if key[0] == kind]

    # A click on a new node changes the current one and clicks it. A click on the current one only clicks it.
    def mousePressEvent(self, event) -> None:
        self._pressed_new = False
        super().mousePressEvent(event)

    def _moved(self, item: QTreeWidgetItem | None, _previous=None) -> None:
        if item is not None and len(item.data(0, Qt.UserRole)) > 1:
            self._pressed_new = True
            self.pick(*item.data(0, Qt.UserRole))

    def _clicked(self, item: QTreeWidgetItem) -> None:
        key = item.data(0, Qt.UserRole)
        if len(key) == 1:
            item.setExpanded(not item.isExpanded())
        elif not self._pressed_new:
            self.pick(*key)
