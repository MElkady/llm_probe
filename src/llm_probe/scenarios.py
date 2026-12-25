"""Curated coding scenarios: YAML data, validation, and GuideLLM JSONL conversion."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import yaml


class ScenarioError(Exception):
    """Raised when a scenario file is malformed."""


@dataclass(frozen=True)
class Scenario:
    name: str
    system: str | None
    prompt: str


def load_scenarios(path: Path | Traversable) -> list[Scenario]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ScenarioError(f"{path}: top level must be a mapping")
    rows = raw.get("scenarios")
    if not isinstance(rows, list) or not rows:
        raise ScenarioError(f"{path}: 'scenarios' must be a non-empty list")
    scenarios: list[Scenario] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        scenario = _parse_row(row, index, path)
        if scenario.name in seen:
            raise ScenarioError(f"{path}: duplicate scenario name {scenario.name!r}")
        seen.add(scenario.name)
        scenarios.append(scenario)
    return scenarios


def to_guidellm_jsonl(scenarios: list[Scenario]) -> str:
    lines = [json.dumps({"messages": _messages(s)}, sort_keys=True) for s in scenarios]
    return "\n".join(lines) + "\n"


def scenario_hash(scenarios: list[Scenario]) -> str:
    rows = [
        json.dumps({"name": s.name, "system": s.system, "prompt": s.prompt}, sort_keys=True)
        for s in scenarios
    ]
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def _parse_row(row: Any, index: int, path: Path | Traversable) -> Scenario:
    where = f"{path}: scenarios[{index}]"
    if not isinstance(row, dict):
        raise ScenarioError(f"{where}: must be a mapping")
    name = row.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ScenarioError(f"{where}: 'name' must be a non-empty string")
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ScenarioError(f"{where}: 'prompt' must be a non-empty string")
    system = row.get("system")
    if system is not None and not isinstance(system, str):
        raise ScenarioError(f"{where}: 'system' must be a string or null")
    return Scenario(name=name.strip(), system=system, prompt=prompt)


def _messages(scenario: Scenario) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if scenario.system is not None:
        messages.append({"role": "system", "content": scenario.system})
    messages.append({"role": "user", "content": scenario.prompt})
    return messages
