"""Typed access to the dashboard's editable TOML configuration."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded once from ``config/app.toml``."""

    values: dict[str, Any]

    def section(self, name: str) -> dict[str, Any]:
        value = self.values.get(name, {})
        if not isinstance(value, dict):
            raise ValueError(f"Configuration section {name!r} must be a table.")
        return value

    @property
    def application(self) -> dict[str, Any]:
        return self.section("application")

    @property
    def data(self) -> dict[str, Any]:
        return self.section("data")

    @property
    def allocation(self) -> dict[str, Any]:
        return self.section("allocation")

    @property
    def monte_carlo(self) -> dict[str, Any]:
        return self.section("monte_carlo")

    @property
    def plots(self) -> dict[str, Any]:
        return self.section("plots")


def _parse_value(raw_value: str) -> Any:
    value = raw_value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.startswith("["):
        return ast.literal_eval(value.replace("true", "True").replace("false", "False"))
    if value.startswith('"') or value.startswith("'"):
        return ast.literal_eval(value)
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _read_toml(path: Path) -> dict[str, Any]:
    """Read the simple table/key/value TOML used by this project on Python 3.10+."""
    values: dict[str, Any] = {}
    current: dict[str, Any] | None = None
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section_name = line[1:-1]
            current = values.setdefault(section_name, {})
            continue
        if current is None or "=" not in line:
            raise ValueError(f"Invalid configuration at {path}:{line_number}")
        key, raw_value = line.split("=", 1)
        current[key.strip().strip('"')] = _parse_value(raw_value)
    return values


def load_config(path: Path | None = None) -> AppConfig:
    config_path = path or Path(__file__).resolve().parents[2] / "config" / "app.toml"
    try:
        return AppConfig(values=_read_toml(config_path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"Dashboard configuration was not found: {config_path}") from exc


CONFIG = load_config()
