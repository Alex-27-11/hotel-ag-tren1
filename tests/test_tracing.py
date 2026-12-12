from __future__ import annotations

import os
import sys
import types

import pytest

from app import tracing
from app.config import get_settings

LANGFUSE_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")


@pytest.fixture(autouse=True)
def _clean_langfuse_env(monkeypatch):
    for name in LANGFUSE_VARS:
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _enable(monkeypatch, public="pk-test", secret="sk-test", base_url="https://langfuse.example"):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)
    monkeypatch.setenv("LANGFUSE_BASE_URL", base_url)
    get_settings.cache_clear()


def _fake_langfuse(monkeypatch, handler_class):
    module = types.ModuleType("langfuse.langchain")
    module.CallbackHandler = handler_class
    package = types.ModuleType("langfuse")
    package.langchain = module
    monkeypatch.setitem(sys.modules, "langfuse", package)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", module)


def test_tracing_is_off_without_keys():
    assert tracing.tracing_callbacks() == []


def test_keys_are_passed_through_environment(monkeypatch):
    _enable(monkeypatch)
    captured: dict[str, str | None] = {}

    class FakeHandler:
        def __init__(self) -> None:
            captured["public_key"] = os.environ.get("LANGFUSE_PUBLIC_KEY")
            captured["secret_key"] = os.environ.get("LANGFUSE_SECRET_KEY")
            captured["base_url"] = os.environ.get("LANGFUSE_BASE_URL")

    _fake_langfuse(monkeypatch, FakeHandler)

    callbacks = tracing.tracing_callbacks()
    assert len(callbacks) == 1
    assert captured == {
        "public_key": "pk-test",
        "secret_key": "sk-test",
        "base_url": "https://langfuse.example",
    }


def test_missing_package_disables_tracing(monkeypatch):
    _enable(monkeypatch)
    monkeypatch.setitem(sys.modules, "langfuse", None)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", None)

    assert tracing.tracing_callbacks() == []


def test_handler_failure_does_not_break_the_request(monkeypatch):
    _enable(monkeypatch)

    class BrokenHandler:
        def __init__(self) -> None:
            raise RuntimeError("langfuse недоступен")

    _fake_langfuse(monkeypatch, BrokenHandler)

    assert tracing.tracing_callbacks() == []
