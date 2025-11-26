# actors/llm_ai.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Iterable
from abc import ABC, abstractmethod


# ============================================================
# ベースクラス：LLMAI
# ============================================================

@dataclass
class LLMAI(ABC):
    """
    1つの LLM を共通インターフェースで扱うためのベースクラス。
    """

    name: str
    family: str
    modes: List[str] = field(default_factory=lambda: ["normal"])
    enabled: bool = True

    # -------------------------
    # enabled / judge_mode 判定
    # -------------------------
    def should_answer(self, judge_mode: str) -> bool:
        if not self.enabled:
            return False

        if "all" in self.modes:
            return True

        mode = (judge_mode or "normal").lower()
        return mode in [m.lower() for m in self.modes]

    # -------------------------
    # APIキー有無（必要AIだけ override）
    # -------------------------
    def has_api_key(self) -> bool:
        return True

    # -------------------------
    # 実呼び出し
    # -------------------------
    @abstractmethod
    def call(self, messages: List[Dict[str, str]], **kwargs: Any):
        """
        ModelsAI2 などから呼ばれる入口。
        max_tokens などの追加パラメータは **kwargs 経由で
        各サブクラス → adapter へそのまま渡される。
        """
        raise NotImplementedError


# ============================================================
# レジストリ：LLMAIRegistry
# ============================================================

class LLMAIRegistry:
    """ name -> LLMAI のレジストリ """

    def __init__(self, models: Optional[Iterable[LLMAI]] = None) -> None:
        self._models: Dict[str, LLMAI] = {}
        if models:
            for m in models:
                self.add(m)

    def add(self, ai: LLMAI) -> None:
        self._models[ai.name] = ai

    def get(self, name: str) -> Optional[LLMAI]:
        return self._models.get(name)

    def all(self) -> List[LLMAI]:
        return list(self._models.values())

    # -------------------------
    # デフォルト AI 一括登録
    # -------------------------
    @classmethod
    def create_default(cls) -> "LLMAIRegistry":
        # 遅延 import（循環依存防止）
        from actors.llm_adapters.gpt51_ai import GPT51AI
        from actors.llm_adapters.grok_ai import GrokAI
        from actors.llm_adapters.gemini_ai import GeminiAI
        from actors.llm_adapters.hermes_old_ai import HermesOldAI
        from actors.llm_adapters.hermes_new_ai import HermesNewAI
        from actors.llm_adapters.mythomax_ai import MythoMaxAI
        from actors.llm_adapters.psyfighter_ai import PsyfighterAI
        from actors.llm_adapters.llama_ai import LlamaAI

        registry = cls()

        # メインLLM
        registry.add(GPT51AI(enabled=True))
        registry.add(GrokAI(enabled=True))
        registry.add(GeminiAI(enabled=True))

        # Llama（新規／今はオフ）
        registry.add(LlamaAI(enabled=False))

        # Hermes
        registry.add(HermesOldAI(enabled=False))
        registry.add(HermesNewAI(enabled=False))

        # OpenRouter erotic組（今は全部オフ）
        registry.add(MythoMaxAI(enabled=False))
        registry.add(PsyfighterAI(enabled=False))

        return registry
