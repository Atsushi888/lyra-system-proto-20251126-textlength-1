from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import os

from actors.llm_ai import LLMAI
from llm.llm_adapter import HermesBaseAdapter


class MythoMaxAdapter(HermesBaseAdapter):
    def __init__(self) -> None:
        model_id = os.getenv(
            "OPENROUTER_MYTHOMAX_MODEL",
            "gryphe/mythomax-l2-13b",
        )
        super().__init__(name="mythomax", model_id=model_id)
        self.TARGET_TOKENS = 260


class MythoMaxAI(LLMAI):
    def __init__(self, enabled: bool = True) -> None:
        super().__init__(
            name="mythomax",
            family="openrouter-mythomax",
            modes=["all"],
            enabled=enabled,
        )
        self._adapter = MythoMaxAdapter()

    def call(self, messages, **kwargs):
        return self._adapter.call(messages=messages, **kwargs)
