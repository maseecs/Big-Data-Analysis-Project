"""Holds the single immutable application config.

This module is imported by the experiment. It is not run directly.
The name config is assigned once at startup by ConfigLoader.
A later assignment raises.
"""

import sys
import types
from typing import Optional

from recsys.records import AppConfig

config: Optional[AppConfig] = None


class _ConfigModule(types.ModuleType):
    """Module that accepts the config name once after import.

    Instance attributes:
        config (Optional[AppConfig]): Frozen application config, or None before startup.
    """

    _assigned = False

    def __setattr__(self, name: str, value: object) -> None:
        """Assign a module attribute, refusing a second config value.

        Args:
            name (str): Attribute name.
            value (object): Value to store.

        Raises:
            RuntimeError: When config is assigned again.
        """

        if name == "config" and type(self)._assigned:
            raise RuntimeError("Config is already initialized.")
        super().__setattr__(name, value)
        if name == "config":
            type(self)._assigned = True


sys.modules[__name__].__class__ = _ConfigModule
