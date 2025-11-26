from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import os

from actors.llm_ai import LLMAI
from llm.llm_adapter import HermesBaseAdapter


class PsyfighterAdapter(HermesBaseAdapter):
    def __init__(self) -> None:
        model_id = os.getenv(
            "OPENROUTER_PSYFIGHTER_MODEL",
            "TheBloke/psyfighter-13b",
        )
        super().__init__(name="psyfighter", model_id=model_id)
        self.TARGET_TOKENS = 260


class PsyfighterAI(LLMAI):
    def __init__(self, enabled: bool = True) -> None:
        super().__init__(
            name="psyfighter",
            family="openrouter-psyfighter",
            modes=["all"],
            enabled=enabled,
        )
        self._adapter = PsyfighterAdapter()

    def call(self, messages, **kwargs):
        return self._adapter.call(messages=messages, **kwargs)
