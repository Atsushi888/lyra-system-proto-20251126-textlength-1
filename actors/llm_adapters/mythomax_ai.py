from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import os

from actors.llm_ai import LLMAI
from llm.llm_adapter import HermesBaseAdapter


class MythoMaxAdapter(HermesBaseAdapter):
    """
    MythoMax 用の簡易アダプタ。
    HermesBaseAdapter を流用して OpenRouter 経由で叩く。
    """

    def __init__(self) -> None:
        # Streamlit secrets / 環境変数で上書きできるようにしておく
        model_id = os.getenv(
            "OPENROUTER_MYTHOMAX_MODEL",
            "gryphe/mythomax-l2-13b",  # デフォルト（必要に応じて変更推奨）
        )
        super().__init__(
            name="mythomax",
            model_id=model_id,
        )
        # 少し長めに喋らせる
        self.TARGET_TOKENS = 260


class MythoMaxAI(LLMAI):
    """
    MythoMax を Lyra-System に参加させるための LLMAI ラッパ。
    """

    def __init__(self) -> None:
        super().__init__(
            name="mythomax",
            family="openrouter-mythomax",
            modes=["all"],      # judge_mode に関わらず常に参加可能
            enabled=True,
            weight=1.0,
        )
        self._adapter = MythoMaxAdapter()

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        実際の呼び出しは adapter に丸投げ。
        戻り値は (text, usage_dict_or_None) を想定。
        """
        return self._adapter.call(messages=messages, **kwargs)
