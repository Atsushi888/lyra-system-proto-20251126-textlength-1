from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from actors.llm_ai import LLMAI
from llm.llm_adapter import MythoMaxAdapter   # あなたの環境の名称に合わせる（以前のAdapter名）


class MythoMaxAI(LLMAI):
    """
    MythoMax (OpenRouter) 用 LLMAI
    Erotic モードだけに限定していたが、現在は常時参加 (modes=["all"]) に変更
    """

    def __init__(self) -> None:
        super().__init__(
            name="mythomax",
            family="mythomax",
            modes=["all"],          # ← ★ erotic ではなく全モード参加
            enabled=True,           # ← ★ 参加させる
            temperature=0.9,
            top_p=0.95,
        )
        self._adapter = MythoMaxAdapter()

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        return self._adapter.call(messages=messages, **kwargs)
