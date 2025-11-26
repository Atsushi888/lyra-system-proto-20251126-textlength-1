# actors/llm_adapters/gemini_ai.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import GeminiAdapter  # 既存 adapter を再利用


class GeminiAI(LLMAI):
    """
    Google Gemini 2.0 用 LLMAI。
    すべての judge_mode で参加。

    デフォルトでは出力がかなり短かったので、
    max_tokens を増やして中くらいの長さに調整している。
    """

    def __init__(self, enabled: bool = True, max_tokens: int = 340) -> None:
        super().__init__(
            name="gemini",
            family="gemini-2.0",
            modes=["all"],
            enabled=enabled,
        )
        self._adapter = GeminiAdapter()
        self._max_tokens = int(max_tokens)

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        max_tokens = int(kwargs.pop("max_tokens", self._max_tokens))
        return self._adapter.call(
            messages=messages,
            max_tokens=max_tokens,
            **kwargs,
        )
