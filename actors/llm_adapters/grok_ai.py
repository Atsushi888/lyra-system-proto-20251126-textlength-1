from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import GrokAdapter


class GrokAI(LLMAI):
    """
    Grok 用 LLMAI。
    """

    def __init__(self, enabled: bool = True) -> None:
        super().__init__(
            name="grok",
            family="grok-2",
            modes=["all"],
            enabled=enabled,
        )
        self._adapter = GrokAdapter()

    def call(self, messages, **kwargs):
        return self._adapter.call(messages=messages, **kwargs)
