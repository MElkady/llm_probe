from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from llm_probe.scenarios import (
    Scenario,
    ScenarioError,
    load_scenarios,
    scenario_hash,
    to_guidellm_jsonl,
)

_BUNDLED = Path(__file__).resolve().parents[2] / "src" / "llm_probe" / "data" / "coding.yaml"


def _row(name: str, prompt: str = "do the thing", system: str | None = None) -> dict[str, object]:
    row: dict[str, object] = {"name": name, "prompt": prompt}
    if system is not None:
        row["system"] = system
    return row


def _write(tmp_path: Path, *rows: dict[str, object]) -> Path:
    path = tmp_path / "scenarios.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "scenarios": list(rows)}, sort_keys=False))
    return path


def it_loads_bundled_scenarios() -> None:
    scenarios = load_scenarios(_BUNDLED)
    assert len(scenarios) >= 10
    names = [s.name for s in scenarios]
    assert len(set(names)) == len(names)
    assert all(name.strip() for name in names)
    assert all(s.prompt.strip() for s in scenarios)


def it_maps_system_and_user_messages() -> None:
    with_system = Scenario("a", "be terse", "prompt a")
    without = Scenario("b", None, "prompt b")
    lines = to_guidellm_jsonl([with_system, without]).splitlines()
    assert len(lines) == 2
    first, second = (json.loads(line) for line in lines)
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert [m["role"] for m in second["messages"]] == ["user"]
    assert first["messages"][0]["content"] == "be terse"
    assert second["messages"][0]["content"] == "prompt b"


def it_hashes_stably() -> None:
    a, b = Scenario("a", None, "p"), Scenario("b", "s", "q")
    assert scenario_hash([a, b]) == scenario_hash([a, b])
    edited = Scenario("a", None, "p!")
    assert scenario_hash([edited, b]) != scenario_hash([a, b])


def it_rejects_duplicate_names(tmp_path: Path) -> None:
    path = _write(tmp_path, _row("dup"), _row("dup"))
    with pytest.raises(ScenarioError, match="dup"):
        load_scenarios(path)


def it_rejects_empty_prompt(tmp_path: Path) -> None:
    path = _write(tmp_path, _row("x", prompt="   "))
    with pytest.raises(ScenarioError, match="prompt"):
        load_scenarios(path)
