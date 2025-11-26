# actors/llm_adapters/gpt51_ai.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import os

from openai import OpenAI, BadRequestError  # type: ignore

from actors.llm_ai import LLMAI

# 環境変数
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GPT51_MODEL = os.getenv("GPT51_MODEL", "gpt-5.1")

# デフォルトの最大出力トークン数
DEFAULT_MAX_TOKENS = 650


class GPT51AI(LLMAI):
    """
    gpt-5.1 用 LLMAI サブクラス。
    旧 LLMRouter.call_gpt51 のロジックをほぼそのまま内包する。
    """

    def __init__(self, enabled: bool = True) -> None:
        super().__init__(
            name="gpt51",
            family="gpt-5.1",
            modes=["all"],       # 全 judge_mode で参加
            enabled=enabled,
        )
        self._client: Optional[OpenAI] = (
            OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
        )

    # --------------------------------------------------
    # usage 抽出
    # --------------------------------------------------
    @staticmethod
    def _extract_usage(resp: Any) -> Dict[str, Any]:
        usage: Dict[str, Any] = {}
        if getattr(resp, "usage", None) is not None:
            usage = {
                "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
                "completion_tokens": getattr(resp.usage, "completion_tokens", None),
                "total_tokens": getattr(resp.usage, "total_tokens", None),
            }
        return usage

    # --------------------------------------------------
    # 実際の呼び出し
    # --------------------------------------------------
    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        if self._client is None:
            raise RuntimeError("GPT51AI: OPENAI_API_KEY が設定されていません。")

        temperature = float(kwargs.pop("temperature", 0.7))
        top_p = float(kwargs.pop("top_p", 1.0))

        # ★ 長さを変えたいときはここをいじる（または call 側で max_tokens を渡す）
        max_tokens = int(kwargs.pop("max_tokens", DEFAULT_MAX_TOKENS))

        system_prompt = kwargs.pop("system_prompt", None)

        payload = messages
        if system_prompt:
            payload = [{"role": "system", "content": system_prompt}] + messages

        try:
            resp = self._client.chat.completions.create(
                model=GPT51_MODEL,
                messages=payload,
                temperature=temperature,
                top_p=top_p,
                max_completion_tokens=max_tokens,
            )
        except BadRequestError as e:  # type: ignore
            raise RuntimeError(f"GPT51AI BadRequestError: {e}") from e

        # content が空になるケースをケア（finish_reason='length' で起きていた）
        msg = resp.choices[0].message
        raw = getattr(msg, "content", None) or ""
        # text でなく Tool 呼び出しだけ返ってきた場合などに備えたフェイルセーフ
        if isinstance(raw, list):
            # content がチャンク配列で来た場合に結合
            raw = "".join(part.get("text", "") for part in raw if isinstance(part, dict))

        usage = self._extract_usage(resp)
        return raw, usage
