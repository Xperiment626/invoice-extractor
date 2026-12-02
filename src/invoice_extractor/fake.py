"""An offline stand-in for the Anthropic client.

It returns scripted tool calls so the pipeline (parsing, checks, retries, batching,
scoring) can be tested and demoed without an API key. It says nothing about model
quality: offline eval numbers only show that the plumbing works.
"""
from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any, Callable, Iterable

Responder = Callable[[dict[str, Any]], dict[str, Any]]
_ids = itertools.count(1)


def tool_message(tool_input: dict[str, Any], input_tokens: int = 1200, output_tokens: int = 250) -> SimpleNamespace:
    return SimpleNamespace(
        id=f"msg_fake_{next(_ids)}",
        stop_reason="tool_use",
        content=[SimpleNamespace(type="tool_use", id=f"toolu_fake_{next(_ids)}", name="record_invoice", input=tool_input)],
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                              cache_creation_input_tokens=0, cache_read_input_tokens=0),
    )


class _Messages:
    def __init__(self, responder: Responder):
        self._responder = responder
        self.calls: list[dict[str, Any]] = []
        self.batches = _Batches(self)

    def create(self, **request: Any) -> SimpleNamespace:
        self.calls.append(request)
        return tool_message(self._responder(request))


class _Batches:
    def __init__(self, messages: _Messages):
        self._messages = messages
        self._store: dict[str, list[SimpleNamespace]] = {}

    def create(self, requests: Iterable[dict[str, Any]]) -> SimpleNamespace:
        batch_id = f"msgbatch_fake_{next(_ids)}"
        results = []
        for r in requests:
            message = self._messages.create(**r["params"])
            results.append(SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="succeeded", message=message)))
        self._store[batch_id] = results
        return SimpleNamespace(id=batch_id, processing_status="in_progress")

    def retrieve(self, batch_id: str) -> SimpleNamespace:
        return SimpleNamespace(id=batch_id, processing_status="ended" if batch_id in self._store else "in_progress")

    def results(self, batch_id: str) -> list[SimpleNamespace]:
        return self._store[batch_id]


class FakeAnthropic:
    def __init__(self, responder: Responder):
        self.messages = _Messages(responder)


def scripted(responses: list[dict[str, Any]]) -> Responder:
    """Return each response in order, one per call."""
    it = iter(responses)
    return lambda _request: next(it)
