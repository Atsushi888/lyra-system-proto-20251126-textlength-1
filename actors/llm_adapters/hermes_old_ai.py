from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import HermesOldAdapter


class HermesOldAI(LLMAI):
    """
    Hermes 旧系（安定版）。
    """

    def __init__(self, enabled: bool = False) -> None:
        super().__init__(
            name="hermes",
            family="hermes-2",
            modes=["all"],
            enabled=enabled,
        )
        self._adapter = HermesOldAdapter()

    def call(self, messages, **kwargs):
        return self._adapter.call(messages=messages, **kwargs)
