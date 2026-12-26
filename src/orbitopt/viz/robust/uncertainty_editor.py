"""The workbench's Uncertainty editor: which parameters are uncertain, their laws, and the risk criterion (E16-09).

The form holds a run spec of :mod:`orbitopt.viz.robust.config` and the run sizes. Its table
follows the problem on screen (:meth:`UncertaintyEditor.sync`), and
:meth:`UncertaintyEditor.setup` turns the form into the ``RobustSetup`` the robust pair
runs, or refuses with the reason the workbench shows.
"""
from __future__ import annotations

from typing import Any, Mapping

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.robust.config import (LAWS, RISK_CRITERIA, default_distribution, validate_wrapped,
                                        wrapped_document)
from orbitopt.viz.theme import DANGER, INK_SECONDARY

LAW_FIELDS = {"uniform": ("lower", "upper"), "normal": ("mean", "sd"),
              "truncated-normal": ("mean", "sd", "lower", "upper"), "lognormal": ("median", "sigma_log"),
              "exponential": ("rate",)}
"""The numbers each law of the form takes, by their IR names."""
_FORM_KEYS = ("criterion", "uncertain", "alpha", "risk_aversion")
_OFF = ("Solve the problem twice: once with every parameter at its stated value, once with the uncertain ones "
        "spread over a range. The run compares the two plans on the same samples.")
_NO_PARAMETERS = "The problem has no parameters yet. Add one in the Problem editor, and use it in an expression."


class _LawCell(QWidget):
    """The numbers of one law, each behind its name. A law the form cannot edit is kept as it is."""

    changed = Signal()

    def __init__(self, distribution: Mapping[str, Any]):
        super().__init__()
        self._given = dict(distribution)
        self.edits: dict[str, QLineEdit] = {}
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 0, 4, 0)
        for field in LAW_FIELDS.get(self._given["kind"], ()):
            value = self._given.get(field)
            edit = QLineEdit("" if value is None else repr(float(value)).removesuffix(".0"))
            edit.setMaximumWidth(90)
            edit.textChanged.connect(self.changed)
            self.edits[field] = edit
            row.addWidget(QLabel(field))
            row.addWidget(edit)
        if not self.edits:
            row.addWidget(QLabel("as in the loaded file"))
        row.addStretch(1)

    def distribution(self) -> dict[str, Any]:
        if not self.edits:
            return dict(self._given)
        try:
            return {"kind": self._given["kind"], **{f: float(e.text()) for f, e in self.edits.items()}}
        except ValueError:
            raise ValueError("every number of its law must be filled in") from None


class UncertaintyEditor(QWidget):
    """``changed`` fires on every edit of the form, ``toggled`` when the user adds or removes the uncertainty."""

    changed = Signal()
    toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("optimizeColumn")
        self.on = False
        self._filling = False
        self._extra: dict[str, Any] = {}                      # spec keys the form does not show, kept as loaded
        self._parameters: tuple[tuple[str, float], ...] = ()  # what the table shows
        col = QVBoxLayout(self)
        col.setContentsMargins(20, 14, 20, 14)
        col.setSpacing(10)
        col.addWidget(_header("Uncertainty"))
        self.note = QLabel(_OFF)
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {INK_SECONDARY}")
        col.addWidget(self.note)
        self.toggle_button = QPushButton("Add uncertainty")
        self.toggle_button.clicked.connect(lambda: self.toggled.emit(not self.on))
        col.addWidget(self.toggle_button, alignment=Qt.AlignLeft)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color: {DANGER}")
        col.addWidget(self.error_label)
        self.form = QWidget()
        self._build_form()
        col.addWidget(self.form)
        col.addStretch(1)
        self._render()

    def _build_form(self) -> None:
        col = QVBoxLayout(self.form)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(_header("Uncertain parameters"))
        self.parameters = QTableWidget(0, 3)
        self.parameters.setHorizontalHeaderLabels(["uncertain", "law", "values"])
        header = self.parameters.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Fixed)        # cell widgets: content sizing cannot see them
        header.resizeSection(0, 170)
        header.resizeSection(1, 150)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.parameters.verticalHeader().setVisible(False)
        self.parameters.verticalHeader().setDefaultSectionSize(34)
        self.parameters.setMinimumHeight(150)
        col.addWidget(self.parameters)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        col.addLayout(form)
        form.addRow(_header("Risk"))
        self.criterion = QComboBox()
        for key, info in RISK_CRITERIA.items():
            self.criterion.addItem(info["label"], key)
        form.addRow("Criterion", self.criterion)
        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0.5, 0.999)
        self.alpha.setDecimals(3)
        self.alpha.setSingleStep(0.05)
        self.alpha.setToolTip("CVaR: the tail level averaged over. Chance constraints: the probability each "
                              "constraint that reads an uncertain parameter must hold.")
        form.addRow("Level (alpha)", self.alpha)
        self.risk_aversion = QDoubleSpinBox()
        self.risk_aversion.setDecimals(3)
        self.risk_aversion.setRange(0.001, 1000.0)            # the IR needs it above 0
        self.risk_aversion.setSingleStep(0.1)
        self.risk_aversion.setToolTip("Mean-variance: minimise mean + risk aversion x variance")
        form.addRow("Risk aversion", self.risk_aversion)
        form.addRow(_header("Run"))
        self.samples, self.budget, self.seed = QSpinBox(), QSpinBox(), QSpinBox()
        for label, box, low, high, tip in (
                ("Validation samples", self.samples, 32, 8192, "Samples both plans are compared on"),
                ("Solver budget", self.budget, 200, 2000000, "Model evaluations each solve may spend"),
                ("Seed", self.seed, 0, 999999, "The same seed gives the same samples")):
            box.setRange(low, high)
            box.setToolTip(tip)
            form.addRow(label, box)
        self._form = form
        self.clear()
        self.criterion.currentIndexChanged.connect(self._on_criterion)
        for box in (self.alpha, self.risk_aversion, self.samples, self.budget, self.seed):
            box.valueChanged.connect(self._edited)

    # ------------------------------------------------------------------------------------------------ state
    def clear(self) -> None:
        """Off, with every default: a new project."""
        self.on = False
        self._parameters = ()
        self.parameters.setRowCount(0)
        self.load({"criterion": "expectation"}, on=False)

    def load(self, spec: Mapping[str, Any], *, samples: int = 384, budget: int = 200000, seed: int = 0,
             on: bool = True) -> None:
        """Fill the form from ``spec``: its laws land on the table's rows of the same name, the rest unticked."""
        self._filling = True
        try:
            self.on = on
            self.criterion.setCurrentIndex(self.criterion.findData(spec.get("criterion", "expectation")))
            self.alpha.setValue(float(spec.get("alpha") or 0.9))
            self.risk_aversion.setValue(float(spec.get("risk_aversion") or 1.0))
            for box, value in ((self.samples, samples), (self.budget, budget), (self.seed, seed)):
                box.setValue(int(value))
            self._extra = {k: v for k, v in spec.items() if k not in _FORM_KEYS}
            if on:
                laws = {u["name"]: u.get("distribution") for u in spec.get("uncertain", ())}
                self._fill({name: (name in laws, laws.get(name)) for name, _value in self._parameters})
        finally:
            self._filling = False
        self._render()

    def sync(self, problem: Mapping[str, Any] | None) -> None:
        """Follow the problem on screen: a new parameter gets the default law, a known one keeps its row."""
        found = tuple((str(p.get("name", "?")), _number(p.get("value"))) for p in (problem or {}).get("parameters", ()))
        if found != self._parameters:
            kept = self._rows()
            self._parameters = found
            self._filling = True
            try:
                self._fill(kept)
            finally:
                self._filling = False
        self._render()

    def _rows(self) -> dict[str, tuple[bool, dict[str, Any] | None]]:
        out: dict[str, tuple[bool, dict[str, Any] | None]] = {}
        for row in range(self.parameters.rowCount()):
            check = self.parameters.cellWidget(row, 0)
            try:
                law = self.parameters.cellWidget(row, 2).distribution()
            except ValueError:
                law = None
            out[check.text()] = (check.isChecked(), law)
        return out

    def _fill(self, rows: Mapping[str, tuple[bool, Mapping[str, Any] | None]]) -> None:
        for row in range(self.parameters.rowCount()):
            for column in range(self.parameters.columnCount()):
                self._drop_cell(row, column)
        self.parameters.setRowCount(len(self._parameters))
        for row, (name, value) in enumerate(self._parameters):
            ticked, law = rows.get(name, (True, None))
            law = law or _neat(default_distribution(value))
            check = QCheckBox(name)
            check.setChecked(ticked)
            check.toggled.connect(self._edited)
            kinds = QComboBox()
            kinds.addItems([*LAWS, *([] if law["kind"] in LAWS else [law["kind"]])])
            kinds.setCurrentText(law["kind"])
            kinds.currentTextChanged.connect(lambda kind, r=row, v=value: self._on_law(r, kind, v))
            self.parameters.setCellWidget(row, 0, check)
            self.parameters.setCellWidget(row, 1, kinds)
            self._set_law(row, law)

    def _drop_cell(self, row: int, column: int) -> None:
        old = self.parameters.cellWidget(row, column)
        if old is not None:
            old.hide()                      # deleted by a later event, and painted until then
            self.parameters.removeCellWidget(row, column)

    def _set_law(self, row: int, law: Mapping[str, Any]) -> None:
        self._drop_cell(row, 2)
        cell = _LawCell(law)
        cell.changed.connect(self._edited)
        self.parameters.setCellWidget(row, 2, cell)

    def _on_law(self, row: int, kind: str, value: float) -> None:
        """Another law starts from the default range, so it is centred on the parameter's stated value."""
        span = default_distribution(value)
        half = (span["upper"] - span["lower"]) / 2
        start = {"lower": span["lower"], "upper": span["upper"], "mean": value, "sd": half / 2,
                 "median": value if value > 0 else None, "sigma_log": 0.1, "rate": 1 / value if value > 0 else None}
        self._set_law(row, _neat({"kind": kind, **{f: start[f] for f in LAW_FIELDS.get(kind, ())}}))
        self._edited()

    def _on_criterion(self, _index: int) -> None:
        self._extra = {}      # a loaded target, set or ambiguity belongs to the criterion it was loaded with
        self._edited()

    def _edited(self, *_args) -> None:
        if not self._filling:
            self._render()
            self.changed.emit()

    # ----------------------------------------------------------------------------------------------- reading
    def spec(self) -> dict[str, Any]:
        uncertain = []
        for row in range(self.parameters.rowCount()):
            check = self.parameters.cellWidget(row, 0)
            if check.isChecked():
                try:
                    law = self.parameters.cellWidget(row, 2).distribution()
                except ValueError as exc:
                    raise ValueError(f"{check.text()}: {exc}") from None
                uncertain.append({"name": check.text(), "distribution": law})
        if not uncertain:
            raise ValueError("Tick at least one uncertain parameter." if self._parameters else _NO_PARAMETERS)
        return {**self._extra, "criterion": self.criterion.currentData(), "uncertain": uncertain,
                "alpha": self.alpha.value(), "risk_aversion": self.risk_aversion.value()}

    def beyond(self, values: Mapping[str, float]) -> str:
        """Why one of ``values`` (a level or a run size by name) does not fit its field, or an empty text."""
        for key, value in values.items():
            box = getattr(self, key)
            if not box.minimum() <= value <= box.maximum():
                return f"{key} must be from {box.minimum():g} to {box.maximum():.10g}"
            if isinstance(box, QDoubleSpinBox) and round(value, box.decimals()) != value:
                return f"{key} takes {box.decimals()} decimals"
        return ""

    def setup(self, problem: Mapping[str, Any]):
        """The ``RobustSetup`` of the form over ``problem``; ``ValueError`` says what is wrong with it."""
        from orbitopt.viz.workbench.sequence import RobustSetup

        spec = self.spec()
        _wrapper, errors = validate_wrapped(wrapped_document(problem, spec))
        if errors:
            raise ValueError("; ".join(errors[:3]))
        return RobustSetup(spec, samples=self.samples.value(), budget=self.budget.value(), seed=self.seed.value())

    @property
    def summary(self) -> str:
        ticked = sum(self.parameters.cellWidget(r, 0).isChecked() for r in range(self.parameters.rowCount()))
        return f"{self.criterion.currentText().lower()} · {ticked} of {len(self._parameters)}"

    def show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(bool(message))

    def _render(self) -> None:
        self.form.setVisible(self.on)
        self.note.setText(_OFF if self.on or self._parameters else f"{_OFF}\n\n{_NO_PARAMETERS}")
        self.toggle_button.setText("Remove uncertainty" if self.on else "Add uncertainty")
        self.toggle_button.setEnabled(self.on or bool(self._parameters))
        key = self.criterion.currentData()
        self._form.setRowVisible(self.alpha, key in ("cvar", "chance"))      # config._levels reads it for these only
        self._form.setRowVisible(self.risk_aversion, key == "mean-variance")


def _header(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionHeader")
    return label


def _neat(law: Mapping[str, Any]) -> dict[str, Any]:
    """A law the form proposes, without the last digits of its arithmetic."""
    return {k: float(f"{v:.6g}") if isinstance(v, float) else v for k, v in law.items()}


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
