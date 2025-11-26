from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import HermesNewAdapter


class HermesNewAI(LLMAI):
    """
    Hermes 新系（3/4）。
    """

    def __init__(self, enabled: bool = False) -> None:
        super().__init__(
            name="hermes_new",
            family="hermes-4",
            modes=["all"],
            enabled=enabled,
        )
        self._adapter = HermesNewAdapter()

    def call(self, messages, **kwargs):
        return self._adapter.call(messages=messages, **kwargs)
