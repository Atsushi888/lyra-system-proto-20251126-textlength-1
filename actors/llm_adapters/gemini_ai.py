from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import GeminiAdapter


class GeminiAI(LLMAI):
    """
    Google Gemini 2.0 用 LLMAI。
    """

    def __init__(self, enabled: bool = True) -> None:
        super().__init__(
            name="gemini",
            family="gemini-2.0",
            modes=["all"],
            enabled=enabled,
        )
        self._adapter = GeminiAdapter()

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        return self._adapter.call(messages=messages, **kwargs)
