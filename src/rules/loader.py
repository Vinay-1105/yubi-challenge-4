"""YAML configuration loader and rule factory."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.models import RuleConfig, RulesFileConfig
from src.rules.base import Rule

DEFAULT_RULES_PATH = Path(__file__).with_name("rules.yaml")


def load_rules_config(path: Path | str | None = None) -> list[RuleConfig]:
    """Load and validate rule definitions from a YAML file.

    Args:
        path: Optional path to a rules YAML file. Defaults to bundled rules.yaml.

    Returns:
        Ordered list of validated RuleConfig entries.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If the YAML content is invalid or contains duplicate rule IDs.
    """
    rules_path = Path(path) if path is not None else DEFAULT_RULES_PATH
    if not rules_path.exists():
        raise FileNotFoundError(f"Rules configuration file not found: {rules_path}")

    raw_data = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    if raw_data is None:
        raise ValueError(f"Rules configuration file is empty: {rules_path}")

    parsed = RulesFileConfig.model_validate(raw_data)

    seen_ids: set[str] = set()
    for rule_cfg in parsed.rules:
        if rule_cfg.id in seen_ids:
            raise ValueError(f"Duplicate rule id in {rules_path}: {rule_cfg.id}")
        seen_ids.add(rule_cfg.id)

    return list(parsed.rules)


def build_rules(
    configs: list[RuleConfig],
    registry: dict[str, type[Rule]],
    *,
    include_disabled: bool = False,
) -> list[Rule]:
    """Instantiate Rule objects from validated configs and a rule class registry.

    Args:
        configs: Validated rule configurations loaded from YAML.
        registry: Mapping of rule_id -> Rule subclass.
        include_disabled: Whether to instantiate rules with enabled=False.

    Returns:
        Instantiated Rule objects ready for the streaming engine.
    """
    rules: list[Rule] = []
    for cfg in configs:
        if not cfg.enabled and not include_disabled:
            continue
        rule_cls = registry.get(cfg.id)
        if rule_cls is None:
            raise KeyError(f"No rule implementation registered for rule_id='{cfg.id}'")
        rules.append(rule_cls(cfg))
    return rules
