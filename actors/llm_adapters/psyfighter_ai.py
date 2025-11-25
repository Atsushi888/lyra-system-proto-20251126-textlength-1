from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import os

from actors.llm_ai import LLMAI
from llm.llm_adapter import HermesBaseAdapter


class PsyfighterAdapter(HermesBaseAdapter):
    """
    Psyfighter 用の簡易アダプタ。
    HermesBaseAdapter を流用して OpenRouter 経由で叩く。
    """

    def __init__(self) -> None:
        model_id = os.getenv(
            "OPENROUTER_PSYFIGHTER_MODEL",
            "TheBloke/psyfighter-13b",  # デフォルト（必要に応じて変更推奨）
        )
        super().__init__(
            name="psyfighter",
            model_id=model_id,
        )
        # エロ寄り長文でも少し余裕を持たせる
        self.TARGET_TOKENS = 260


class PsyfighterAI(LLMAI):
    """
    Psyfighter を Lyra-System に参加させるための LLMAI ラッパ。
    """

    def __init__(self) -> None:
        super().__init__(
            name="psyfighter",
            family="openrouter-psyfighter",
            modes=["all"],      # judge_mode に関係なく参加可
            enabled=True,
            weight=1.0,
        )
        self._adapter = PsyfighterAdapter()

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        return self._adapter.call(messages=messages, **kwargs)
