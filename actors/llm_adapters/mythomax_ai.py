# actors/llm_adapters/mythomax_ai.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import os

from actors.llm_ai import LLMAI
from llm.llm_adapter import HermesBaseAdapter


class MythoMaxAdapter(HermesBaseAdapter):
    """
    MythoMax 用アダプタ。
    HermesBaseAdapter を流用して OpenRouter 経由で叩く。
    """

    def __init__(self) -> None:
        model_id = os.getenv(
            "OPENROUTER_MYTHOMAX_MODEL",
            "gryphe/mythomax-l2-13b",  # デフォルトモデル
        )
        super().__init__(name="mythomax", model_id=model_id)

        # 日本語長文だと 260 だと足りないので少し余裕を持たせる
        # （HermesBaseAdapter 側で max_tokens に使われる想定）
        self.TARGET_TOKENS = 480

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        - 途中でシーンが飛ばないよう、MythoMax 向けの追加 system プロンプトを差し込む。
        - 既存の messages はそのまま維持。
        """
        extra_sys = {
            "role": "system",
            "content": (
                "これは物語の途中のシーンです。"
                "これまでの会話や状況とつながるように『続きだけ』を書いてください。"
                "新しい設定や登場人物を勝手に追加せず、"
                "現在のフローリアとプレイヤーの関係性・感情を丁寧に膨らませてください。"
                "出力は日本語で、文体は今までのトーンを保ってください。"
            ),
        }

        # 先頭に 1 枚だけ追加 system を差し込む
        patched_messages: List[Dict[str, str]] = [extra_sys] + list(messages)

        return super().call(patched_messages, **kwargs)


class MythoMaxAI(LLMAI):
    """
    MythoMax を Lyra-System に参加させるための LLMAI ラッパ。
    """

    def __init__(self, enabled: bool = True) -> None:
        super().__init__(
            name="mythomax",
            family="openrouter-mythomax",
            modes=["all"],          # judge_mode に関係なく参加可
            enabled=enabled,
        )
        self._adapter = MythoMaxAdapter()

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        return self._adapter.call(messages=messages, **kwargs)
