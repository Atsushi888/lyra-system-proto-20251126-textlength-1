# actors/llm_adapters/llama_ai.py
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import os

from actors.llm_ai import LLMAI
from llm.llm_adapter import HermesBaseAdapter


class LlamaAdapter(HermesBaseAdapter):
    """
    Llama 3.1 系（OpenRouter）アダプタ
    """

    def __init__(self) -> None:
        # Streamlit secrets または環境変数を優先
        model_id = (
            os.getenv("OPENROUTER_LLAMA_MODEL")
            or os.getenv("LLAMA_MODEL")
            or "meta-llama/llama-3.1-70b-instruct"    # ← 旧設定をデフォルトに採用
        )

        super().__init__(
            name="llama",
            model_id=model_id,
        )

        # 通常会話 + エロ補助どちらもほどよく出せる長さ
        self.TARGET_TOKENS = 220


class LlamaAI(LLMAI):
    """
    Llama を Lyra-System に登録するための LLMAI ラッパ
    """

    def __init__(self, enabled: bool = True) -> None:
        super().__init__(
            name="llama",
            family="openrouter-llama",
            modes=["all"],      # normal / erotic / judge_mode 全対応
            enabled=enabled,
        )

        self._adapter = LlamaAdapter()

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        return self._adapter.call(messages=messages, **kwargs)
