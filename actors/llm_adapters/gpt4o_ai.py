from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import GPT4oAdapter


class GPT4oAI(LLMAI):
    """
    gpt-4o の枠だけ残すための LLMAI。
    """

    def __init__(self, enabled: bool = False) -> None:
        super().__init__(
            name="gpt4o",
            family="gpt-4o",
            modes=["none"],   # どの judge_mode でも参加不可
            enabled=enabled,
        )
        self._adapter = GPT4oAdapter()

    def call(self, messages, **kwargs):
        return self._adapter.call(messages=messages, **kwargs)
