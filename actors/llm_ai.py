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
    1つの LLM（gpt51 / grok / gemini / hermes / mythomax / psyfighter …）を
    共通インターフェースで扱うためのベースクラス。
    """

    # 例: "gpt51", "grok", "gemini", "hermes", "mythomax", "psyfighter"
    name: str

    # 例: "gpt-5.1", "grok-2", "gemini-1.5", "hermes-4" などの系列名
    family: str

    # 参加させる judge_mode のリスト
    # 例: ["normal"], ["erotic"], ["normal", "erotic"], ["all"]
    modes: List[str] = field(default_factory=lambda: ["normal"])

    # 完全に無効化したいときは False
    enabled: bool = True

    # --------------------------------------------------------
    # 参加可否
    # --------------------------------------------------------
    def should_answer(self, judge_mode: str) -> bool:
        """
        このターンの judge_mode に対して、この AI を参加させるかどうか。
        """
        if not self.enabled:
            return False

        if "all" in self.modes:
            return True

        mode = (judge_mode or "normal").lower()
        return mode in [m.lower() for m in self.modes]

    # --------------------------------------------------------
    # APIキー有無チェック（必要なものだけオーバーライド）
    # --------------------------------------------------------
    def has_api_key(self) -> bool:
        """
        必要に応じてサブクラス側でオーバーライドして、
        環境変数などをチェックする。
        デフォルトは True（キー不要のローカルモデル等を想定）。
        """
        return True

    # --------------------------------------------------------
    # 実際の呼び出し
    # --------------------------------------------------------
    @abstractmethod
    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Any:
        """
        実際に LLM を呼び出して結果を返す。
        戻り値は ModelsAI2 側で (text, usage_dict) に正規化されるので、
        サブクラス側は adapter の戻り値をそのまま返して OK。
        """
        raise NotImplementedError


# ============================================================
# レジストリ：LLMAIRegistry
# ============================================================

class LLMAIRegistry:
    """
    name -> LLMAI のレジストリ。

    - create_default() で、Lyra が標準で使う AI を全部登録。
    - ModelsAI2 などは registry.all() で一括取得して回す。
    """

    def __init__(self, models: Optional[Iterable[LLMAI]] = None) -> None:
        self._models: Dict[str, LLMAI] = {}
        if models is not None:
            for m in models:
                self.add(m)

    # -------------------------------
    # 追加・取得
    # -------------------------------
    def add(self, ai: LLMAI) -> None:
        self._models[ai.name] = ai

    def get(self, name: str) -> Optional[LLMAI]:
        return self._models.get(name)

    def all(self) -> List[LLMAI]:
        return list(self._models.values())

    # 追加便利メソッド：enabled なものだけ
    def all_enabled(self) -> List[LLMAI]:
        return [m for m in self._models.values() if m.enabled]

    # 追加便利メソッド：judge_mode ごとの候補
    def filter_by_mode(self, judge_mode: str) -> List[LLMAI]:
        return [
            m
            for m in self._models.values()
            if m.should_answer(judge_mode)
        ]

    # -------------------------------
    # デフォルト構成
    # -------------------------------
    @classmethod
    def create_default(cls) -> "LLMAIRegistry":
        """
        Lyra-System 標準の AI 群を登録したレジストリを生成する。

        ※ 循環インポートを避けるため、ここで遅延 import する。
        """
        # 基本陣
        from actors.llm_adapters.gpt51_ai import GPT51AI
        from actors.llm_adapters.grok_ai import GrokAI
        from actors.llm_adapters.gemini_ai import GeminiAI
        from actors.llm_adapters.hermes_old_ai import HermesOldAI
        from actors.llm_adapters.hermes_new_ai import HermesNewAI

        # 新規えっち担当（OpenRouter）
        from actors.llm_adapters.mythomax_ai import MythoMaxAI
        from actors.llm_adapters.psyfighter_ai import PsyfighterAI

        registry = cls()

        # ここに追加する順番が、UI 上の並び順の目安になる
        # ======= メインLLM（通常回答） =======
        registry.add(GPT51AI(enabled=False))
        registry.add(GrokAI(enabled=False))
        registry.add(GeminiAI(enabled=False))

        # ======= サブLLM（erotic補助） =======
        registry.add(HermesOldAI(enabled=False))
        registry.add(HermesNewAI(enabled=False))

        # ======= 新規参戦（OpenRouter系） =======
        registry.add(MythoMaxAI(enabled=True))
        registry.add(PsyfighterAI(enabled=True))

        return registry
