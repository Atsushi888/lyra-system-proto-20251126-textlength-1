# actors/models_ai2.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

from actors.llm_ai import LLMAIRegistry, LLMAI


class ModelsAI2:
    """
    新マルチLLM集約クラス（LLMAI ベース）。

    - AnswerTalker から messages と judge_mode を受け取る
    - LLMAIRegistry に登録された AI 達を一巡させて結果を集約する
    - 戻り値は llm_meta["models"] 用の dict
    """

    def __init__(
        self,
        llm_manager: Optional[Any] = None,
        registry: Optional[LLMAIRegistry] = None,
    ) -> None:
        # いまのところ llm_manager は未使用だが、将来拡張用に残しておく
        self.llm_manager = llm_manager
        # レジストリ（未指定なら標準構成を生成）
        self.registry: LLMAIRegistry = registry or LLMAIRegistry.create_default()

    # ------------------------------------------------------
    # メイン処理
    # ------------------------------------------------------
    def collect(
        self,
        messages: List[Dict[str, str]],
        mode: str = "normal",
    ) -> Dict[str, Any]:
        """
        全登録 LLMAI に同じ messages を投げて結果を集める。
        """
        if not messages:
            return {}

        results: Dict[str, Any] = {}
        mode_key = (mode or "normal").lower()

        # ★ここが重要修正ポイント★
        #   self.registry.all() は「リスト」を返すので、そのまま回す。
        for ai in self.registry.all():
            name = ai.name

            # ----------------------------------------------
            # 1) APIキーチェック
            # ----------------------------------------------
            try:
                has_key = ai.has_api_key()
            except Exception as e:
                # has_api_key 自体が落ちた場合
                results[name] = {
                    "status": "error",
                    "len(text)": 0,
                    "text": "",
                    "usage": {},
                    "error": f"has_api_key() failed: {e}",
                }
                continue

            # ----------------------------------------------
            # 2) enabled / mode フィルタ
            # ----------------------------------------------
            if (not ai.enabled) or (not ai.should_answer(mode_key)):
                results[name] = {
                    "status": "disabled_by_config_or_mode",
                    "len(text)": 0,
                    "text": "",
                    "usage": {},
                    "error": None,
                }
                continue

            if not has_key:
                results[name] = {
                    "status": "disabled_by_config",
                    "len(text)": 0,
                    "text": "",
                    "usage": {},
                    "error": "missing api key",
                }
                continue

            # ----------------------------------------------
            # 3) 実際に呼び出し
            # ----------------------------------------------
            try:
                # 各 LLMAI 側の call() は (text, usage_dict_or_None) を返す想定
                raw, usage = ai.call(messages=messages, mode=mode_key)
                text = raw or ""

                results[name] = {
                    "status": "ok",
                    "len(text)": len(text),
                    "text": text,
                    "usage": usage or {},
                    "error": None,
                }
            except Exception as e:
                results[name] = {
                    "status": "error",
                    "len(text)": 0,
                    "text": "",
                    "usage": {},
                    "error": str(e),
                }

        return results
