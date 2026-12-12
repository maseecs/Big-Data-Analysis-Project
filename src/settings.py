"""Holds the single immutable application config.

This module is imported by the experiment. It is not run directly.
The name config is assigned once at startup by ConfigLoader.
"""

from typing import Optional

from code.src.records import AppConfig

config: Optional[AppConfig] = None
