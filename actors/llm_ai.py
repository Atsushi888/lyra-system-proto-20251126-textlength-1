from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

# === LLMAI Base =============================================================

class LLMAI:
    """
    各 LLM を共通インターフェイスで扱うための基底クラス。
    """

    def __init__(
        self,
        name: str,
        family: str,
        modes: List[str] = None,
        enabled: bool = True,
        temperature: float = 0.7,
        top_p: float = 1.0,
    ) -> None:
        self.name = name
        self.family = family
        self.modes = modes or ["all"]
        self.enabled = enabled
        self.temperature = temperature
        self.top_p = top_p

    # ---- 参加判定 ----
    def should_answer(self, mode: str) -> bool:
        if not self.enabled:
            return False
        if "all" in self.modes:
            return True
        return mode in self.modes

    # ---- 呼び出し ----
    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        raise NotImplementedError


# === レジストリ ==============================================================

_LLM_REGISTRY: Dict[str, LLMAI] = {}


def register_llm_ai(ai: LLMAI) -> None:
    _LLM_REGISTRY[ai.name] = ai


def get_llm_registry() -> Dict[str, LLMAI]:
    return _LLM_REGISTRY


# === 初期ロード（必要に応じて動的構成） =========================================

def init_default_llm_registry() -> Dict[str, LLMAI]:
    """
    デバッグ用構成：
    gpt51 / grok / gemini / hermes_old / hermes_new を全て非参加。
    MythoMax / Psyfighter のみ常時参加させる。
    """

    if _LLM_REGISTRY:
        return _LLM_REGISTRY

    # --- 既存 import ---
    from actors.llm_adapters.gpt51_ai import GPT51AI
    from actors.llm_adapters.grok_ai import GrokAI
    from actors.llm_adapters.gemini_ai import GeminiAI
    from actors.llm_adapters.hermes_old_ai import HermesOldAI
    from actors.llm_adapters.hermes_new_ai import HermesNewAI

    from actors.llm_adapters.mythomax_ai import MythoMaxAI
    from actors.llm_adapters.psyfighter_ai import PsyfighterAI

    # --- 非参加組 ---
    register_llm_ai(GPT51AI(enabled=False, modes=["none"]))
    register_llm_ai(GrokAI(enabled=False, modes=["none"]))
    register_llm_ai(GeminiAI(enabled=False, modes=["none"]))
    register_llm_ai(HermesOldAI(enabled=False, modes=["none"]))
    register_llm_ai(HermesNewAI(enabled=False, modes=["none"]))

    # --- 参加組（常時）---
    register_llm_ai(MythoMaxAI())
    register_llm_ai(PsyfighterAI())

    return _LLM_REGISTRY
