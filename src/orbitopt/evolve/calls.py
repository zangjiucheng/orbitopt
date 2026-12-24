"""Model calls that are paid for once, counted always and replayable.

``CountedCalls`` stands between the proposer and a real provider. Before a call goes out it writes a line to
``calls.jsonl``; the reply goes to ``cassette.jsonl`` before anything else sees it. After a crash the two files tell
what happened: a reply on the cassette is served again instead of bought again, and a call without a reply is counted
as spent, with every token it could have used. So the caps hold across any number of crashes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from orbitopt.agent.providers import (
    BudgetExceededError,
    ChatProvider,
    MalformedResponseError,
    ProviderAccountError,
    RecordingProvider,
    ReplayProvider,
    StructuredOutputError,
    Usage,
    UsageMeter,
)

from .database import append_line, drop_torn_line, read_lines

CASSETTE, CALLS = "cassette.jsonl", "calls.jsonl"
MESSAGE_OVERHEAD_TOKENS = 16


class AccountRefused(RuntimeError):
    """The provider refused the account. It is not a ``ProviderError``, so it is not recorded as a reply and the run
    can be resumed with a working key."""


@dataclass(frozen=True)
class Spent:
    calls: int
    tokens: int
    lost: int
    """Calls sent whose reply was never recorded."""


def token_bound(request) -> int:
    """More tokens than ``request`` and its reply can use: no token is shorter than a byte."""
    return request.max_tokens + sum(len((message.content or "").encode()) + MESSAGE_OVERHEAD_TOKENS
                                    for message in request.messages)


def spent(directory: Path) -> Spent:
    replies = read_lines(directory / CASSETTE)[1:]
    answered = Counter(reply["digest"] for reply in replies)
    unanswered = []
    for call in read_lines(directory / CALLS):
        if answered[call["request"]]:
            answered[call["request"]] -= 1
        else:
            unanswered.append(call)
    tokens = sum(reply["response"]["usage"]["total"] for reply in replies if "response" in reply)
    return Spent(len(replies) + len(unanswered), tokens + sum(call["token_bound"] for call in unanswered),
                 len(unanswered))


class _Clean(ChatProvider):
    """The provider's own replies, reduced to text that can be written as UTF-8."""

    def __init__(self, inner: ChatProvider):
        super().__init__()
        self.inner, self.name, self.model = inner, inner.name, getattr(inner, "model", None)

    def complete(self, request):
        def clean(text):
            return text if text is None else str(text).encode("utf-8", "replace").decode()

        try:
            response = self.inner.complete(request)
        except ProviderAccountError as error:
            raise AccountRefused(str(error)) from error
        except StructuredOutputError as error:
            raise MalformedResponseError("the reply was a tool call, not text") from error
        return replace(response, text=clean(response.text), parsed=None, tool_calls=(), model=clean(response.model),
                       finish_reason=clean(response.finish_reason), raw_id=clean(response.raw_id))


class CountedCalls(ChatProvider):
    """``inner`` with a cassette, a call log and hard caps, all in ``directory``."""

    def __init__(self, inner: ChatProvider, directory: Path, max_calls: int, max_tokens: int):
        super().__init__()
        self.name, self.model = inner.name, getattr(inner, "model", None)
        self._log = directory / CALLS
        for path in (self._log, directory / CASSETTE):
            drop_torn_line(path)
        self._live = RecordingProvider(_Clean(inner), directory / CASSETTE)
        self._recorded = ReplayProvider(directory / CASSETTE)
        before = spent(directory)
        self._budget = UsageMeter(max_calls=max_calls, max_tokens=max_tokens, reserve_request=token_bound)
        self._budget.calls, self._budget.usage = before.calls, Usage(0, 0, before.tokens)

    def complete(self, request):
        if self._recorded.pending(request):
            return self._recorded.complete(request)
        self._budget.before_call(request)
        append_line(self._log, {"request": request.digest(), "token_bound": token_bound(request)})
        response = self._live.complete(request)
        try:
            self._budget.record(response.usage, response)
        except BudgetExceededError:
            pass  # this reply is paid for and usable; the next call is refused
        return response
