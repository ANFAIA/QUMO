"""Offline tests of watch/provider_watch.py: field extraction and what counts as a change."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "watch" / "provider_watch.py"
_SPEC = importlib.util.spec_from_file_location("provider_watch", _PATH)
watch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(watch)

SPEC = {
    "paths": {"/jobs": {"post": {
        "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Job"}}}},
        "responses": {"201": {}, "400": {}},
    }}},
    "components": {"schemas": {"Job": {
        "type": "object", "required": ["shots"],
        "properties": {"shots": {"type": "integer", "description": "ignored"},
                       "parent": {"$ref": "#/components/schemas/Job"}},
    }}},
}


def test_fields_follow_refs_stop_at_cycles_and_skip_errors():
    fields = watch.operation_fields(SPEC, "post /jobs")
    assert "request.shots (required)" in fields
    assert "request.shots: integer" in fields
    assert "response 201" in fields
    assert not any("400" in f or "ignored" in f for f in fields)


def test_removed_operation_is_reported():
    old = {"openapi": {"post /jobs": watch.operation_fields(SPEC, "post /jobs")}}
    new = {"openapi": {"post /jobs": watch.operation_fields({"paths": {}}, "post /jobs")}}
    assert any("added `MISSING" in line for line in watch.diff(old, new))


def test_live_and_sdk_changes():
    old = {"live": {"status": 401}, "sdk x": {"version": "1.0", "files": {"a.py": "1"}}}
    assert watch.diff(old, old) == []
    new = {"live": {"status": 404}, "sdk x": {"version": "1.1", "files": {"a.py": "2"}}}
    text = "\n".join(watch.diff(old, new))
    assert "401 -> 404" in text and "1.0 -> 1.1" in text and "`a.py`" in text


def test_a_section_that_failed_today_is_not_a_change():
    assert watch.diff({"live": {"status": 401}}, {}) == []


def test_field_names_drop_values():
    assert watch.field_names([{"a": 1}, {"a": 2, "b": {"c": 3}}]) == ["$[].a", "$[].b", "$[].b.c"]
