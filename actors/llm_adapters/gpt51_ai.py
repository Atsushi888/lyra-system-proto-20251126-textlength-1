# actors/llm_adapters/gpt51_ai.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import os

from actors.llm_ai import LLMAI
from llm.llm_adapter import GPT51Adapter


class GPT51AI(LLMAI):
    """
    gpt-5.1 用 LLMAI サブクラス。
    旧 LLMRouter.call_gpt51 のロジックは llm_adapter.GPT51Adapter に集約し、
    ここでは LLMAI インターフェースとの橋渡しだけ行う。
    """

    def __init__(
        self,
        enabled: bool = True,
        max_tokens: Optional[int] = None,
    ) -> None:
        super().__init__(
            name="gpt51",
            family="gpt-5.1",
            modes=["all"],      # すべての judge_mode で参加
            enabled=enabled,
        )
        self._adapter = GPT51Adapter()
        self._max_tokens = max_tokens

    # ModelsAI2 側の早期スキップ用
    def has_api_key(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY", ""))

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        # llm_ai.create_default() から渡された max_tokens を、明示指定が無いときだけ反映
        if (
            self._max_tokens is not None
            and "max_tokens" not in kwargs
            and "max_completion_tokens" not in kwargs
        ):
            kwargs["max_tokens"] = int(self._max_tokens)

        return self._adapter.call(messages=messages, **kwargs)
