"""What a new run is, as one plain object.

``RunConfig`` is the only way to start a run from the app: the new-run card edits one, and a chat can produce one
from the same JSON (``from_dict``). An object that exists is valid; ``ConfigError.problems`` names each bad field.
"""
from __future__ import annotations

import re
from dataclasses import MISSING, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Mapping

from orbitopt.evolve.loop import Caps, Settings
from orbitopt.evolve.suites import SUITES
from orbitopt.llm_env import ProviderConfigError, key_missing, provider_spec

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
#: field -> smallest and largest value, for the whole-number fields
LIMITS = {"programs": (1, 100_000), "runs": (1, 100), "seed": (0, 2**31 - 1), "max_evaluations": (1, 2**31 - 1),
          "max_seconds": (1, 30 * 86_400), "max_calls": (1, 100_000), "max_tokens": (1, 2**31 - 1)}


class ConfigError(ValueError):
    """``problems`` maps each bad field to what is wrong with it."""

    def __init__(self, problems: Mapping[str, str]):
        super().__init__("; ".join(f"{name}: {text}" for name, text in problems.items()))
        self.problems = dict(problems)


def _bad_numbers(config) -> dict[str, str]:
    problems = {}
    for name in (field.name for field in fields(config) if field.name in LIMITS):
        value, (low, high) = getattr(config, name), LIMITS[name]
        if type(value) is not int or not low <= value <= high:
            problems[name] = f"must be a whole number from {low:,} to {high:,}"
    return problems


@dataclass(frozen=True)
class ModelCaps:
    """The most the configured provider may be used over the whole run, resumed sessions included."""

    max_calls: int = 50
    max_tokens: int = 500_000

    def __post_init__(self):
        if problems := _bad_numbers(self):
            raise ConfigError(problems)


@dataclass(frozen=True)
class RunConfig:
    """``model=None`` asks no model: new programs are random changes to the numbers of earlier ones."""

    name: str
    suite: str = "gravity-assist"
    model: ModelCaps | None = None
    programs: int = 50
    runs: int = 3
    seed: int = 0
    max_evaluations: int = 5_000_000
    max_seconds: int = 3600

    def __post_init__(self):
        problems = _bad_numbers(self)
        if not isinstance(self.name, str) or not NAME.fullmatch(self.name):
            problems["name"] = "use letters, digits, dots, dashes and underscores, and start with a letter or digit"
        if self.suite not in SUITES:
            problems["suite"] = f"must be one of {', '.join(SUITES)}"
        if self.model is not None and not isinstance(self.model, ModelCaps):
            problems["model"] = "must be null or the caps on calls and tokens"
        if problems:
            raise ConfigError(problems)

    @classmethod
    def from_dict(cls, data: Mapping) -> RunConfig:
        values = _known(cls, data)
        if isinstance(values.get("model"), Mapping):
            values["model"] = ModelCaps(**_known(ModelCaps, values["model"]))
        return cls(**values)

    def arguments(self, directory: Path) -> list[str]:
        """The ``orbitopt`` command line that runs this in ``directory``."""
        options = {"-o": directory, "--suite": self.suite, "--programs": self.programs, "--runs": self.runs,
                   "--seed": self.seed, "--max-evaluations": self.max_evaluations, "--max-seconds": self.max_seconds}
        if self.model:
            options |= {"--provider": "env", "--max-calls": self.model.max_calls,
                        "--max-tokens": self.model.max_tokens}
        return ["evolve", "run", *(str(part) for option in options.items() for part in option)]

    def room_needed(self) -> tuple[int, int]:
        """Evaluations and seconds that must still fit under the caps before the loop starts its first program:
        the worst case of the baseline and of the held-out grading. The same sum as ``evolve.loop._Search``."""
        train, holdout = SUITES[self.suite]()
        settings = Settings(Caps(self.programs, self.max_evaluations, self.max_seconds), runs=self.runs)
        graded_at_the_end = settings.finalists + 1
        evaluations = (holdout.scorer_calls(self.runs) * graded_at_the_end + train.scorer_calls(self.runs)
                       + train.with_budget_share(settings.screen_share).scorer_calls(1))
        sandboxed_runs = (len(holdout.problems) * self.runs * graded_at_the_end
                          + len(train.problems) * (1 + self.runs))
        return evaluations, round(sandboxed_runs * settings.limits.wall_s)


def _known(cls, data: Mapping) -> dict:
    names = {field.name for field in fields(cls)}
    required = {field.name for field in fields(cls) if field.default is MISSING}
    problems = {str(key): "is not a setting of a run" for key in data if key not in names}
    problems |= {name: "is missing" for name in required - set(data)}
    if problems:
        raise ConfigError(problems)
    return dict(data)


def new_name(suite: str, folder: Path, now: datetime | None = None) -> str:
    """A run name that ``folder`` does not have yet."""
    stem = name = f"{suite}-{now or datetime.now():%Y%m%d-%H%M}"
    count = 1
    while (folder / name).exists():
        count += 1
        name = f"{stem}-{count}"
    return name


@dataclass(frozen=True)
class Provider:
    """The model provider the ``LLM_*`` variables describe. ``ready`` is False when it needs a key and has none.
    The key itself is never read here."""

    label: str
    ready: bool
    key_status: str


def configured_provider(environ: Mapping[str, str] | None = None) -> Provider | None:
    try:
        spec = provider_spec(environ)
    except ProviderConfigError:
        return None
    if spec is None:
        return None
    label = f"{spec['kind']} · {spec['model']}"
    if not spec.get("api_key_env"):
        return Provider(label, True, "This provider needs no API key.")
    missing = key_missing(spec, environ)
    return Provider(label, not missing, f"API key: {'not configured' if missing else 'configured'}.")
