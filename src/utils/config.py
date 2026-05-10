from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


class ConfigError(RuntimeError):
    pass


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_config_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    if not p.is_absolute():
        root_candidate = project_root() / p
        if root_candidate.exists():
            return root_candidate
    raise ConfigError(f"Config file does not exist: {p}")


def _assert_dict(data: Any, path: Path) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a mapping: {path}")
    return data


def load_config(path: str | Path) -> Dict[str, Any]:
    p = resolve_config_path(path)

    suffix = p.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise ConfigError("PyYAML is required to load YAML configs. Install pyyaml.")
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return _assert_dict(data, p)

    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        return _assert_dict(data, p)

    raise ConfigError(f"Unsupported config extension: {suffix}")


def save_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))
