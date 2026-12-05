"""Policy rules package: config loading, base class, and rule registry."""

from src.rules.base import Rule
from src.rules.implementations import RULE_REGISTRY
from src.rules.loader import DEFAULT_RULES_PATH, build_rules, load_rules_config

__all__ = [
    "DEFAULT_RULES_PATH",
    "RULE_REGISTRY",
    "Rule",
    "build_rules",
    "load_rules_config",
]
