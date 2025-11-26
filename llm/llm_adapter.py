# llm/llm_adapter.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import os
import logging

from openai import OpenAI as OpenAIClient
import requests

logger = logging.getLogger(__name__)


# ============================================================
# 共通ヘルパ
# ============================================================

def _extract_part_text(part: Any) -> str:
    """
    ChatCompletionMessage.content の 1 パーツから素のテキストを取り出す。
    - 新 SDK のオブジェクト (p.text.value など)
    - dict 形式
    - 素の str
    のどれでも処理できるようにする。
    """
    if part is None:
        return ""

    if isinstance(part, str):
        return part

    # オブジェクトに .text 属性があるパターン
    t = getattr(part, "text", None)
    if t is not None:
        v = getattr(t, "value", None)
        if isinstance(v, str):
            return v
        if isinstance(t, str):
            return t
        if isinstance(t, dict):
            v = t.get("value") or t.get("content") or ""
            if isinstance(v, str):
                return v

    # dict 形式
    if isinstance(part, dict):
        t = part.get("text")
        if isinstance(t, dict):
            v = t.get("value") or t.get("content") or ""
            if isinstance(v, str):
                return v
        elif isinstance(t, str):
            return t

    return str(part)


def _split_text_and_usage_from_openai_completion(
    completion: Any,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    OpenAI ChatCompletion オブジェクトから text/usage を取り出す。
    gpt-5.1 のように message.content が「パーツのリスト」になっている形にも対応。
    """
    text = ""
    usage_dict: Optional[Dict[str, Any]] = None

    try:
        choices = getattr(completion, "choices", None) or []
        if choices:
            msg = getattr(choices[0], "message", None)
            if msg is not None:
                content_obj = getattr(msg, "content", "") or ""

                if isinstance(content_obj, str):
                    # 普通のテキスト
                    text = content_obj
                elif isinstance(content_obj, list):
                    # パーツ配列
                    parts: List[str] = []
                    for p in content_obj:
                        s = _extract_part_text(p)
                        if s:
                            parts.append(s)
                    text = "".join(parts)
                else:
                    text = str(content_obj)

                # content が空で、refusal 側にだけメッセージがあるケースの保険
                if not text:
                    refusal = getattr(msg, "refusal", None)
                    if refusal is not None:
                        r_text = getattr(refusal, "message", None) or getattr(
                            refusal, "reason", None
                        )
                        if isinstance(r_text, str):
                            text = r_text

    except Exception:
        logger.exception("OpenAI completion parse error")
        text = ""

    usage = getattr(completion, "usage", None)
    if usage is not None:
        try:
            usage_dict = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            }
        except Exception:
            usage_dict = None

    return text, usage_dict


def _split_text_and_usage_from_dict(
    data: Dict[str, Any],
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    OpenRouter / Grok / その他の dict レスポンスから text/usage を取り出す。
    """
    text = ""
    usage_dict: Optional[Dict[str, Any]] = None

    try:
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            text = msg.get("content", "") or ""
    except Exception:
        logger.exception("LLM dict response parse error")
        text = ""

    if "usage" in data:
        usage_dict = data.get("usage")

    return text, usage_dict


def _normalize_max_tokens(kwargs: Dict[str, Any]) -> None:
    """
    OpenAI の新 API では max_tokens ではなく max_completion_tokens を使う。
    - 呼び出し側が max_tokens を指定してきた場合：
        * max_completion_tokens が未指定ならコピー
        * その後 max_tokens キーは削除
    こうしておけば、gpt-5.1 のように max_tokens を拒否するモデルでも安全。
    """
    if "max_completion_tokens" in kwargs:
        kwargs.pop("max_tokens", None)
        return

    max_tokens = kwargs.pop("max_tokens", None)
    if max_tokens is not None:
        kwargs["max_completion_tokens"] = max_tokens


# ============================================================
# Base Adapter
# ============================================================

class BaseLLMAdapter:
    """
    各ベンダーごとの LLM 呼び出しをカプセル化する基底クラス。
    """

    name: str = ""
    TARGET_TOKENS: Optional[int] = None

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        raise NotImplementedError


# ============================================================
# OpenAI 系 Adapters (GPT-4o / GPT-5.1)
# ============================================================

class OpenAIChatAdapter(BaseLLMAdapter):
    """
    OpenAI Chat Completions 用の共通アダプタ。
    - max_tokens / max_completion_tokens のどちらでも受け付ける
    - gpt-5.1 の「content が分割パーツ」形式にも対応
    """

    def __init__(
        self,
        name: str,
        model_id: str,
        env_key: str = "OPENAI_API_KEY",
    ) -> None:
        self.name = name
        self.model_id = model_id
        api_key = os.getenv(env_key, "")
        self._client: Optional[OpenAIClient] = (
            OpenAIClient(api_key=api_key) if api_key else None
        )

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:

        if self._client is None:
            raise RuntimeError(f"{self.name}: OpenAI API キーが設定されていません。")

        # Lyra 内部用キーワードは API に渡さない
        for k in ("mode", "judge_mode"):
            kwargs.pop(k, None)

        # デフォルト max_tokens
        if (
            self.TARGET_TOKENS is not None
            and "max_tokens" not in kwargs
            and "max_completion_tokens" not in kwargs
        ):
            kwargs["max_completion_tokens"] = int(self.TARGET_TOKENS)

        _normalize_max_tokens(kwargs)

        last_exc: Optional[Exception] = None

        for attempt in range(2):  # 最大 1 回だけリトライ
            try:
                completion = self._client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    **kwargs,
                )

                text, usage = _split_text_and_usage_from_openai_completion(completion)

                if not text.strip() and attempt == 0:
                    # 1 回目で空文字だったら、max_tokens を減らしてリトライ
                    if "max_completion_tokens" in kwargs:
                        kwargs["max_completion_tokens"] = max(
                            64, int(kwargs["max_completion_tokens"]) // 2
                        )
                    elif "max_tokens" in kwargs:
                        kwargs["max_tokens"] = max(
                            64, int(kwargs["max_tokens"]) // 2
                        )
                    continue

                # ここまで来たら、そのまま返す（空文字でも例外にしない）
                return text, usage

            except Exception as e:
                last_exc = e
                logger.exception(
                    "%s: OpenAI call failed (attempt=%s)", self.name, attempt + 1
                )

        # 通信エラーなどで 2 回とも失敗した場合だけ例外
        if last_exc is not None:
            raise RuntimeError(f"{self.name}: OpenAI call failed after retry: {last_exc}")

        # 念のためのフォールバック
        return "", None


class GPT4oAdapter(OpenAIChatAdapter):
    """
    gpt-4o-mini 用アダプタ。
    （今後 AnswerTalker 側では使わず、別用途で使う想定）
    """

    def __init__(self) -> None:
        super().__init__(name="gpt4o", model_id="gpt-4o-mini")
        self.TARGET_TOKENS = None


class GPT51Adapter(OpenAIChatAdapter):
    """
    gpt-5.1 用アダプタ。
    出力が長くなりがちなので、やや短めの max_completion_tokens をデフォルトにする。
    """

    def __init__(self) -> None:
        super().__init__(name="gpt51", model_id="gpt-5.1")
        self.TARGET_TOKENS = 220


# ============================================================
# OpenRouter（Hermes）Adapters：旧版／新版
# ============================================================

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
HERMES_MODEL_OLD_DEFAULT = os.getenv(
    "OPENROUTER_HERMES_MODEL",
    "nousresearch/hermes-2-pro-mistral",
)


class HermesBaseAdapter(BaseLLMAdapter):
    """
    Hermes 系モデルの共通基底アダプタ。
    """

    def __init__(self, name: str, model_id: str) -> None:
        self.name = name
        self.model_id = model_id
        self._endpoint = OPENROUTER_BASE_URL.rstrip("/") + "/chat/completions"
        self._api_key = os.getenv("OPENROUTER_API_KEY", "")

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        if not self._api_key:
            raise RuntimeError("OPENROUTER_API_KEY が設定されていません。")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
        }

        if self.TARGET_TOKENS is not None and "max_tokens" not in kwargs:
            kwargs["max_tokens"] = int(self.TARGET_TOKENS)

        payload.update(kwargs)

        resp = requests.post(
            self._endpoint,
            headers=headers,
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return _split_text_and_usage_from_dict(data)


class HermesOldAdapter(HermesBaseAdapter):
    def __init__(self) -> None:
        super().__init__(
            name="hermes",
            model_id=HERMES_MODEL_OLD_DEFAULT,
        )
        self.TARGET_TOKENS = 260


class HermesNewAdapter(HermesBaseAdapter):
    def __init__(self) -> None:
        super().__init__(
            name="hermes_new",
            model_id="nousresearch/hermes-4-70b",
        )
        self.TARGET_TOKENS = 320


# ============================================================
# xAI（Grok）Adapter
# ============================================================

class GrokAdapter(BaseLLMAdapter):
    """
    xAI Grok 用アダプタ。
    デフォルトは短文傾向のため、やや長めの max_tokens を標準にする。
    """

    def __init__(
        self,
        name: str = "grok",
        model_id: str = "grok-2-latest",
    ) -> None:
        self.name = name
        self.model_id = model_id
        self._endpoint = "https://api.x.ai/v1/chat/completions"
        self._api_key = os.getenv("GROK_API_KEY", "")
        self.TARGET_TOKENS = 480

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        if not self._api_key:
            raise RuntimeError("GROK_API_KEY が設定されていません。")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
        }

        if self.TARGET_TOKENS is not None and "max_tokens" not in kwargs:
            kwargs["max_tokens"] = int(self.TARGET_TOKENS)

        payload.update(kwargs)

        resp = requests.post(
            self._endpoint,
            headers=headers,
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return _split_text_and_usage_from_dict(data)


# ============================================================
# Google Gemini Adapter
# ============================================================

class GeminiAdapter(BaseLLMAdapter):
    """
    Google Gemini 2.0 用アダプタ。
    Flash 系は超短文になりやすいので、やや長めの maxOutputTokens を標準にする。
    """

    def __init__(
        self,
        name: str = "gemini",
        model_id: str = "gemini-2.0-flash-exp",
    ) -> None:
        self.name = name
        self.model_id = model_id
        self._endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent"
        )
        self._api_key = os.getenv("GEMINI_API_KEY", "")
        self.TARGET_TOKENS = 400

    def _to_gemini_contents(
        self,
        messages: List[Dict[str, str]],
    ) -> List[Dict[str, Any]]:
        contents: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "user")
            text = m.get("content", "")
            contents.append(
                {
                    "role": "user" if role != "assistant" else "model",
                    "parts": [{"text": text}],
                }
            )
        return contents

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY が設定されていません。")

        params: Dict[str, Any] = {
            "contents": self._to_gemini_contents(messages),
        }

        if self.TARGET_TOKENS is not None and "generationConfig" not in kwargs:
            kwargs["generationConfig"] = {
                "maxOutputTokens": int(self.TARGET_TOKENS),
            }

        params.update(kwargs)

        resp = requests.post(
            self._endpoint,
            params={"key": self._api_key},
            json=params,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()

        text = ""
        try:
            cands = data.get("candidates") or []
            if cands:
                parts = cands[0].get("content", {}).get("parts", [])
                if parts:
                    text = parts[0].get("text", "") or ""
        except Exception:
            logger.exception("Gemini response parse error")

        return text, None
