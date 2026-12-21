"""The graphical plan editor's model: edits are data, the IR validator is the judge.

Mirrors ``orbitopt.viz.optimize.editing`` for the E18-02 plan IR. The editor
holds the plan's JSON form (``doc``), the document it started from (``base``)
and the ordered list of :class:`PlanEdit` operations applied since. Every edit
re-runs :func:`~orbitopt.mission.plan.parse_plan` against the supported tools,
so the errors shown are the IR's own (code, JSON-pointer path, message) and
the digest shown is the IR's digest. ``apply_edits(base, edits)`` rebuilds the
exact document, so a reviewed plan can be proved to be the drafted plan plus
the recorded edits. ``locked_fingerprint`` movement is surfaced, never hidden:
an edit that weakens a locked constraint or a budget is visible as such.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from orbitopt.mission.plan import MissionPlan

SECTIONS = ("stages", "resources", "constraints", "verifier_requirements")
FIELDS = {
    "stages": ("id", "kind", "tool_id", "depends_on", "description"),
    "resources": ("name", "kind", "limit", "unit"),
    "constraints": ("name", "subject", "sense", "value", "unit", "origin", "locked"),
    "verifier_requirements": ("name", "method", "observable", "required", "tolerance", "description"),
}
NUMERIC = frozenset({"limit", "value", "tolerance"})
BOOLEAN = frozenset({"required", "locked"})


@dataclass(frozen=True)
class PlanEdit:
    """One graphical change: ``set`` a field of item ``index``, ``add`` an item, or ``remove`` item ``index``."""

    op: Literal["set", "add", "remove"]
    section: str
    index: int = -1
    field: str = ""
    value: Any = None

    def __post_init__(self):
        if self.section not in SECTIONS:
            raise ValueError(f"unknown section {self.section!r}")
        if self.op not in ("set", "add", "remove"):
            raise ValueError(f"unknown edit op {self.op!r}")
        if self.op == "set" and self.field not in FIELDS[self.section]:
            raise ValueError(f"{self.section} has no editable field {self.field!r}")

    def to_dict(self) -> dict:
        return {"op": self.op, "section": self.section, "index": self.index,
                "field": self.field, "value": self.value}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlanEdit":
        return cls(data["op"], data["section"], int(data["index"]), data.get("field", ""), data.get("value"))


def new_item(section: str, doc: Mapping[str, Any]) -> dict:
    """A fresh item for ``section`` with a name not yet used in it."""
    used = {item.get("id") or item.get("name") for item in doc.get(section) or []}
    stem = {"stages": "stage", "resources": "resource", "constraints": "constraint",
            "verifier_requirements": "check"}[section]
    name = next(f"{stem}-{i}" for i in range(1, 10_000) if f"{stem}-{i}" not in used)
    return {
        "stages": {"id": name, "kind": "custom", "outputs": []},
        "resources": {"name": name, "kind": "compute", "limit": 1.0, "unit": ""},
        "constraints": {"name": name, "subject": "propellant", "sense": "<=", "value": 0.0, "unit": "",
                        "origin": "user"},
        "verifier_requirements": {"name": name, "method": "analytical", "observable": "value", "required": True},
    }[section]


def coerce(field_name: str, text: str) -> Any:
    """A table cell's text as the value an edit stores; bad numbers stay as typed so validation reports them."""
    text = text.strip()
    if field_name in NUMERIC:
        if text == "":
            return None
        try:
            return float(text)
        except ValueError:
            return text
    if field_name in BOOLEAN:
        return text.lower() in ("true", "yes", "1", "on")
    if field_name == "depends_on":
        return [part.strip() for part in text.split(",") if part.strip()]
    if field_name == "tool_id" and text == "":
        return None
    return text


def apply_edit(doc: Mapping[str, Any], edit: PlanEdit) -> dict:
    """The document after ``edit`` (a new dict; ``doc`` is unchanged). ``IndexError`` for a missing item."""
    out = copy.deepcopy(dict(doc))
    items = out.setdefault(edit.section, [])
    if edit.op == "add":
        item = copy.deepcopy(edit.value) if isinstance(edit.value, Mapping) else new_item(edit.section, out)
        items.append(item)
        return out
    if not 0 <= edit.index < len(items):
        raise IndexError(f"{edit.section} has no item {edit.index}")
    if edit.op == "remove":
        del items[edit.index]
        return out
    items[edit.index][edit.field] = edit.value
    return out


def apply_edits(base: Mapping[str, Any], edits) -> dict:
    doc = copy.deepcopy(dict(base))
    for edit in edits:
        doc = apply_edit(doc, edit)
    return doc


@dataclass(frozen=True)
class Issue:
    """One validation error, shaped like the IR's ``PlanError``."""

    path: str
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.path or '/'}: [{self.code}] {self.message}"


def validate_doc(doc: Mapping[str, Any], supported_tools=()):
    """``(plan, ())`` for a valid document, ``(None, issues)`` otherwise; never raises."""
    from orbitopt.mission.plan import InvalidPlanError, parse_plan

    try:
        return parse_plan(doc, supported_tools=frozenset(supported_tools)), ()
    except InvalidPlanError as exc:
        return None, tuple(Issue(e.path, e.code.value, e.message) for e in exc.errors)
    except Exception as exc:  # noqa: BLE001 -- user input is a boundary: any failure is a shown error
        return None, (Issue("", "invalid_plan", f"{type(exc).__name__}: {exc}"),)


@dataclass(frozen=True)
class PlanDraft:
    """The editor's state: where it started, what was changed, and what the IR validator says now."""

    base: Mapping[str, Any]
    supported_tools: frozenset
    edits: tuple[PlanEdit, ...] = ()
    doc: Mapping[str, Any] = field(default=None)  # type: ignore[assignment]
    plan: Any = None
    issues: tuple[Issue, ...] = ()

    @classmethod
    def start(cls, base: Mapping[str, Any], *, supported_tools=()) -> "PlanDraft":
        plan, issues = validate_doc(base, supported_tools)
        return cls(copy.deepcopy(dict(base)), frozenset(supported_tools), (), copy.deepcopy(dict(base)),
                   plan, issues)

    def apply(self, edit: PlanEdit) -> "PlanDraft":
        doc = _drop_stale_approval(apply_edit(self.doc, edit))
        plan, issues = validate_doc(doc, self.supported_tools)
        return PlanDraft(self.base, self.supported_tools, self.edits + (edit,), doc, plan, issues)

    @property
    def valid(self) -> bool:
        return self.plan is not None

    @property
    def digest(self) -> str | None:
        return None if self.plan is None else self.plan.digest()

    @property
    def locked_fingerprint(self) -> str | None:
        return None if self.plan is None else self.plan.locked_fingerprint()

    @property
    def protected_changed(self) -> bool:
        """Whether locked constraints or budgets moved from the base (both must be valid)."""
        if self.plan is None:
            return False
        # Compare against the base as written, valid or not: fixing an
        # unrelated error must not hide a weakened budget.
        try:
            base_fp = MissionPlan.from_dict(self.base).locked_fingerprint()
        except Exception:  # an unparseable base cannot vouch for anything
            return True
        return self.plan.locked_fingerprint() != base_fp

    def issues_for(self, section: str, index: int) -> tuple[Issue, ...]:
        prefix = f"/{section}/{index}"
        return tuple(i for i in self.issues if i.path == prefix or i.path.startswith(prefix + "/"))

    @property
    def diff(self) -> tuple[PlanChange, ...]:
        """The field-level difference between ``base`` and the current ``doc``."""
        return diff_plans(self.base, self.doc)


@dataclass(frozen=True)
class PlanChange:
    """One difference between two plan documents, keyed by item id/name.

    ``kind`` is ``"changed"`` (one field of a matched item), ``"added"``
    (a whole item present only in the edited document) or ``"removed"``.
    For ``"changed"`` ``field`` names the field and ``before``/``after``
    hold its values; for added/removed ``field`` is ``""`` and ``after`` /
    ``before`` hold the whole item.
    """

    section: str  # a SECTIONS name, or "plan" for top-level fields
    key: str
    kind: str  # "changed" | "added" | "removed"
    field: str = ""
    before: Any = None
    after: Any = None

    def to_dict(self) -> dict:
        return {"section": self.section, "key": self.key, "kind": self.kind,
                "field": self.field, "before": self.before, "after": self.after}


def _item_key(section: str, item: Mapping[str, Any]) -> str:
    return str(item.get("id") or item.get("name") or "")


def diff_plans(base: Mapping[str, Any], edited: Mapping[str, Any]) -> tuple[PlanChange, ...]:
    """Field-level diff of two plan documents, matched by item id/name.

    Matching by key (not row position) means reordering an item is not a
    change, and an edit made through :class:`PlanEdit` shows up as exactly
    the field it set. Top-level ``id``/``version``/``title``/``description``/
    ``spacecraft_id`` are compared as a ``"plan"`` section. Values compare
    with ``==``; a key present in one document but not the other is an
    addition/removal of that field.
    """
    changes: list[PlanChange] = []
    for field_name in ("id", "version", "title", "description", "spacecraft_id"):
        if base.get(field_name) != edited.get(field_name):
            changes.append(PlanChange("plan", "", "changed", field_name,
                                      base.get(field_name), edited.get(field_name)))
    for section in SECTIONS:
        before_items = [i for i in base.get(section) or [] if isinstance(i, Mapping)]
        after_items = [i for i in edited.get(section) or [] if isinstance(i, Mapping)]
        after_by_key = {_item_key(section, i): i for i in after_items}
        seen: set[str] = set()
        for item in before_items:
            key = _item_key(section, item)
            seen.add(key)
            other = after_by_key.get(key)
            if other is None:
                changes.append(PlanChange(section, key, "removed", "", dict(item), None))
                continue
            for field_name in sorted(set(item) | set(other)):
                if item.get(field_name) != other.get(field_name):
                    changes.append(PlanChange(section, key, "changed", field_name,
                                              item.get(field_name), other.get(field_name)))
        for item in after_items:
            if _item_key(section, item) not in seen:
                changes.append(PlanChange(section, _item_key(section, item), "added", "", None, dict(item)))
    return tuple(changes)


def render_plan_diff(changes: Sequence[PlanChange] | tuple[PlanChange, ...]) -> str:
    """The display form of :func:`diff_plans`: one line per change."""
    if not changes:
        return "(no changes from base)"
    lines = []
    for change in changes:
        where = change.section if not change.key else f"{change.section}[{change.key}]"
        if change.kind == "changed":
            lines.append(f"~ {where}.{change.field}: {change.before!r} -> {change.after!r}")
        elif change.kind == "added":
            lines.append(f"+ {where}: {change.after!r}")
        else:
            lines.append(f"- {where}: {change.before!r}")
    return "\n".join(lines)


def _drop_stale_approval(doc: dict) -> dict:
    """Drop an approval the edit has made stale, so the edited plan can be re-approved.

    A description/title edit keeps the digest and so keeps the approval.
    """
    approval = doc.get("approval")
    if not isinstance(approval, Mapping):
        return doc
    try:
        digest = MissionPlan.from_dict({k: v for k, v in doc.items() if k != "approval"}).digest()
    except Exception:
        digest = None
    if digest != approval.get("plan_digest"):
        doc = {k: v for k, v in doc.items() if k != "approval"}
    return doc


def blank_plan(plan_id: str = "studio-plan") -> dict:
    """A minimal valid template: one tool-less stage, nothing else."""
    return {"schemaVersion": "1.0", "id": plan_id, "version": "0.1.0",
            "stages": [{"id": "work", "kind": "custom", "outputs": []}]}
