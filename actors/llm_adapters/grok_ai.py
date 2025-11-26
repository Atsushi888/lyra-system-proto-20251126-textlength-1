# actors/llm_adapters/grok_ai.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import GrokAdapter  # 既存 adapter を再利用


class GrokAI(LLMAI):
    """
    xAI Grok 用 LLMAI。
    すべての judge_mode で参加させる。

    デフォルトの出力量がやや短かったので、
    max_tokens を 360 程度に引き上げている。
    """

    def __init__(self, enabled: bool = True, max_tokens: int = 360) -> None:
        super().__init__(
            name="grok",
            family="grok-2",
            modes=["all"],
            enabled=enabled,
        )
        self._adapter = GrokAdapter()
        self._max_tokens = int(max_tokens)

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        # adapter 側のデフォルトより少し長めにしゃべらせる
        max_tokens = int(kwargs.pop("max_tokens", self._max_tokens))
        return self._adapter.call(
            messages=messages,
            max_tokens=max_tokens,
            **kwargs,
        )
