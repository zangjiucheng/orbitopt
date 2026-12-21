"""Plan Review: the graphical editor for a mission plan (E18-04).

A :class:`PlanDraft` (``orbitopt.mission.plan_editing``) holds the state;
this panel only renders it. Each section is a table whose cells edit the
plan through :class:`PlanEdit` operations, so every cell change re-runs the
IR validator and the digest on screen is the IR's digest. The review text is
``orbitopt.mission.review.render_review_report``: validity, per-stage
applicability against the tool registry, the tools' assumptions, resource
budgets and missing requirements. The diff text is
``orbitopt.mission.plan_editing.render_plan_diff`` over ``PlanDraft.diff``:
every edit since the base, keyed by item. Approval goes through
``approve_resolved`` bound to the digest shown, and is only offered while
the draft validates.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from orbitopt.mission.plan import InvalidPlanError
from orbitopt.mission.plan_editing import FIELDS, PlanDraft, PlanEdit, coerce, render_plan_diff
from orbitopt.mission.review import approve_resolved, render_review_report, review_plan


def _cell_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


class PlanReviewPanel(QWidget):
    """Graphical plan editor over a :class:`PlanDraft`, with review and approval."""

    plan_changed = Signal()
    approved = Signal(object)  # the approved MissionPlan

    def __init__(self, *, supported_tools=(), registry=None, parent: QWidget | None = None):
        super().__init__(parent)
        if registry is not None:
            supported_tools = tuple(spec.tool_id for spec in registry.list())
        self._supported_tools = tuple(supported_tools)
        self._registry = registry
        self.draft: PlanDraft | None = None
        self._updating = False

        layout = QVBoxLayout(self)
        self.digest_label = QLabel("No plan loaded")
        layout.addWidget(self.digest_label)
        self.review_text = QPlainTextEdit()
        self.review_text.setReadOnly(True)
        self.review_text.setObjectName("plan-review")
        layout.addWidget(self.review_text)
        self.diff_text = QPlainTextEdit()
        self.diff_text.setReadOnly(True)
        self.diff_text.setObjectName("plan-diff")
        layout.addWidget(self.diff_text)
        self.tabs = QTabWidget()
        self._tables: dict[str, QTableWidget] = {}
        for section, fields in FIELDS.items():
            table = QTableWidget(0, len(fields))
            table.setHorizontalHeaderLabels(list(fields))
            table.setObjectName(f"plan-{section}")
            table.cellChanged.connect(lambda row, col, s=section: self._on_cell_changed(s, row, col))
            self._tables[section] = table
            tabs_page = QWidget()
            page_layout = QVBoxLayout(tabs_page)
            page_layout.addWidget(table)
            buttons = QWidget()
            from PySide6.QtWidgets import QHBoxLayout
            row = QHBoxLayout(buttons)
            add = QPushButton(f"Add {section[:-1] if section.endswith('s') else section}")
            add.clicked.connect(lambda s=section: self._add_row(s))
            remove = QPushButton("Remove selected")
            remove.clicked.connect(lambda s=section: self._remove_row(s))
            row.addWidget(add)
            row.addWidget(remove)
            page_layout.addWidget(buttons)
            self.tabs.addTab(tabs_page, section.replace("_", " "))
        layout.addWidget(self.tabs)
        approval_row = QWidget()
        from PySide6.QtWidgets import QHBoxLayout
        row = QHBoxLayout(approval_row)
        self.approver = QLineEdit()
        self.approver.setPlaceholderText("Approver")
        self.approved_at = QLineEdit()
        self.approved_at.setPlaceholderText("Approved at (ISO 8601)")
        self.approve_button = QPushButton("Approve")
        self.approve_button.clicked.connect(self._approve)
        row.addWidget(self.approver)
        row.addWidget(self.approved_at)
        row.addWidget(self.approve_button)
        layout.addWidget(approval_row)

    # ------------------------------------------------------------------ state
    def set_plan(self, doc, *, supported_tools=None) -> None:
        """Load ``doc`` (a plan dict) as the draft to edit and review."""
        if supported_tools is not None:
            self._supported_tools = tuple(supported_tools)
        self.draft = PlanDraft.start(doc, supported_tools=self._supported_tools)
        self._refresh()

    def _refresh(self) -> None:
        if self.draft is None:
            return
        self._updating = True
        try:
            for section, table in self._tables.items():
                items = self.draft.doc.get(section) or []
                table.setRowCount(len(items))
                for row, item in enumerate(items):
                    for col, field_name in enumerate(FIELDS[section]):
                        cell = QTableWidgetItem(_cell_text(item.get(field_name)))
                        table.setItem(row, col, cell)
            if self.draft.plan is not None:
                report = review_plan(self.draft.plan, registry=self._registry)
                self.review_text.setPlainText(render_review_report(report))
                self.digest_label.setText(f"Digest: {self.draft.digest}"
                                          + ("  (locked constraints or budgets changed from base)"
                                             if self.draft.protected_changed else ""))
            else:
                self.review_text.setPlainText("\n".join(str(i) for i in self.draft.issues)
                                              or "Invalid plan")
                self.digest_label.setText("Digest: — (invalid plan)")
            self.approve_button.setEnabled(self.draft.valid)
            self.diff_text.setPlainText(render_plan_diff(self.draft.diff))
        finally:
            self._updating = False
        self.plan_changed.emit()

    def _apply(self, edit: PlanEdit) -> None:
        if self.draft is None or self._updating:
            return
        try:
            self.draft = self.draft.apply(edit)
        except IndexError:
            return
        self._refresh()

    def _on_cell_changed(self, section: str, row: int, col: int) -> None:
        if self.draft is None or self._updating:
            return
        item = QTableWidgetItem(self._tables[section].item(row, col).text())
        self._apply(PlanEdit("set", section, row, FIELDS[section][col],
                             coerce(FIELDS[section][col], item.text())))

    def _add_row(self, section: str) -> None:
        self._apply(PlanEdit("add", section))

    def _remove_row(self, section: str) -> None:
        row = self._tables[section].currentRow()
        if row >= 0:
            self._apply(PlanEdit("remove", section, row))

    def _approve(self) -> None:
        if self.draft is None or self.draft.plan is None:
            return
        try:
            approved = approve_resolved(self.draft.plan, self.approver.text().strip(),
                                        self.approved_at.text().strip(),
                                        expected_digest=self.draft.digest, registry=self._registry,
                                        supported_tools=self._supported_tools)
        except (InvalidPlanError, ValueError) as exc:
            self.review_text.setPlainText(f"Not approved: {exc}")
            return
        self.approved.emit(approved)
