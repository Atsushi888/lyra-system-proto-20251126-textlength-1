from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LLMAI:
    """
    1つの LLM エージェント（gpt51 / grok / gemini / hermes / mythomax / psyfighter など）
    を表すベースクラス。

    - name:   論理名（"gpt51", "mythomax", ...）
    - family: モデル系統名（"gpt-5.1", "openrouter-mythomax" など）
    - modes:  参加モード（["all"] or ["normal","erotic","debate"] など）
    - enabled: そのエージェントを有効にするか
    - weight: JudgeAI 側での重み付け用ヒント（今後拡張予定）
    """

    name: str
    family: str
    modes: List[str] = field(default_factory=lambda: ["all"])
    enabled: bool = True
    weight: float = 1.0

    def __init__(
        self,
        name: str,
        family: str,
        modes: Optional[List[str]] = None,
        enabled: bool = True,
        weight: float = 1.0,
    ) -> None:
        self.name = name
        self.family = family
        self.modes = [m.lower() for m in (modes or ["all"])]
        self.enabled = bool(enabled)
        self.weight = float(weight)

    # -------------------------------------------------
    # 参加可否判定
    # -------------------------------------------------
    def should_answer(self, judge_mode: str) -> bool:
        """
        現在の judge_mode に対して、このエージェントが参加すべきかどうか。
        """
        if not self.enabled:
            return False

        if "all" in self.modes:
            return True

        mode_key = (judge_mode or "normal").lower()
        return mode_key in self.modes

    # -------------------------------------------------
    # 実際の呼び出し（サブクラスで実装）
    # -------------------------------------------------
    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ):
        """
        サブクラスで実装必須。
        戻り値は (text, usage_dict_or_None) 想定。
        """
        raise NotImplementedError

    # -------------------------------------------------
    # メタ情報
    # -------------------------------------------------
    def get_props(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "modes": list(self.modes),
            "enabled": self.enabled,
            "weight": self.weight,
        }


# ===========================================================
# エージェント生成ファクトリ
# ===========================================================

def build_default_llm_agents() -> Dict[str, LLMAI]:
    """
    Lyra-System 標準の LLM エージェント群を生成する。

    いまのテスト方針：
      - gpt51 / grok / gemini / hermes(old/new) は「参加しない」
      - MythoMax / Psyfighter だけ参加
    """

    # ここで遅延 import して循環依存を避ける
    from actors.llm_adapters.gpt51_ai import GPT51AI
    from actors.llm_adapters.grok_ai import GrokAI
    from actors.llm_adapters.gemini_ai import GeminiAI
    from actors.llm_adapters.hermes_old_ai import HermesOldAI
    from actors.llm_adapters.hermes_new_ai import HermesNewAI
    from actors.llm_adapters.mythomax_ai import MythoMaxAI
    from actors.llm_adapters.psyfighter_ai import PsyfighterAI

    agents: Dict[str, LLMAI] = {
        "gpt51": GPT51AI(),
        "grok": GrokAI(),
        "gemini": GeminiAI(),
        "hermes": HermesOldAI(),
        "hermes_new": HermesNewAI(),
        "mythomax": MythoMaxAI(),
        "psyfighter": PsyfighterAI(),
    }

    # 🔧 現在のデバッグ方針：
    #   - gpt51 / grok / gemini / hermes(old/new) は一旦「参加しない」
    #   - MythoMax / Psyfighter だけで挙動を確認する
    for key in ["gpt51", "grok", "gemini", "hermes", "hermes_new"]:
        if key in agents:
            agents[key].enabled = False

    # MythoMax / Psyfighter はクラス側デフォルト enabled=True のまま
    return agents


def get_default_llm_agents() -> Dict[str, LLMAI]:
    """
    既存コードから呼びやすいように別名も用意。
    """
    return build_default_llm_agents()
