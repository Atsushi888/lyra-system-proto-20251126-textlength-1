from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import PsyfighterAdapter   # あなたのAdapter名に合わせる


class PsyfighterAI(LLMAI):
    """
    Psyfighter (OpenRouter) 用 LLMAI
    現在は常時参加とするため modes=["all"]
    """

    def __init__(self) -> None:
        super().__init__(
            name="psyfighter",
            family="psyfighter",
            modes=["all"],         # ← ★ 常時参加化
            enabled=True,
            temperature=0.9,
            top_p=0.95,
        )
        self._adapter = PsyfighterAdapter()

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        return self._adapter.call(messages=messages, **kwargs)
