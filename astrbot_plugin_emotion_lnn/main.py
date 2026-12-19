from __future__ import annotations

import asyncio
import re
from pathlib import Path

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star

from .classifier import Classifier
from .emotion_engine import EmotionEngine


class EmotionLNNPlugin(Star):
    def __init__(self, context: Context, config: dict | None = None):
        super().__init__(context)
        self.config = config or {}

        self.data_dir = Path(__file__).parent / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.classifier = Classifier(
            base_url=self.config.get("embedding_url", "http://127.0.0.1:11434"),
            model=self.config.get("embedding_model", "bge-m3"),
        )

        self.engines: dict[str, EmotionEngine] = {}

    def _session_id(self, event: AstrMessageEvent) -> str:
        sid = getattr(event, "unified_msg_origin", None)
        if not sid:
            sid = getattr(event, "session_id", "default")
        return re.sub(r"[^0-9a-zA-Z_-]", "_", str(sid))

    def _get_engine(self, event: AstrMessageEvent) -> EmotionEngine:
        sid = self._session_id(event)
        if sid not in self.engines:
            state_file = self.data_dir / f"emotion_state_{sid}.json"
            self.engines[sid] = EmotionEngine(
                state_file=state_file,
                config={
                    "focus_threshold": self.config.get("focus_threshold", 0.35),
                },
            )
        return self.engines[sid]

    @filter.on_llm_request()
    async def inject_emotion_state(
        self, event: AstrMessageEvent, request: ProviderRequest
    ):
        try:
            user_text = getattr(event, "message_str", "") or ""
            if not user_text:
                return

            engine = self._get_engine(event)

            scores = await asyncio.to_thread(self.classifier.classify, user_text)
            engine.apply_user_emotion(
                scores,
                weight=self.config.get("user_weight", 0.6),
            )

            injection = engine.build_prompt()
            if not injection:
                return

            # 注入到系统提示词；如果版本字段名不同，按日志调整
            if hasattr(request, "system_prompt"):
                request.system_prompt = (
                    (getattr(request, "system_prompt", "") or "")
                    + "\n"
                    + injection
                )
            elif hasattr(request, "prompt"):
                request.prompt = (
                    (getattr(request, "prompt", "") or "")
                    + "\n"
                    + injection
                )
            else:
                logger.warning("[EmotionLNN] 未找到可注入的 prompt/system_prompt 字段")

        except Exception as e:
            logger.warning(f"[EmotionLNN] 注入情绪状态失败: {e}")

    @filter.on_llm_response()
    async def after_llm_response(
        self, event: AstrMessageEvent, response: LLMResponse
    ):
        try:
            ai_text = (
                getattr(response, "completion_text", None)
                or getattr(response, "text", None)
                or getattr(response, "message", None)
            )
            if not ai_text:
                return

            engine = self._get_engine(event)
            asyncio.create_task(self._apply_ai_feedback(engine, str(ai_text)))

        except Exception as e:
            logger.warning(f"[EmotionLNN] 安排 AI 情绪反馈失败: {e}")

    async def _apply_ai_feedback(self, engine: EmotionEngine, text: str):
        try:
            scores = await asyncio.to_thread(self.classifier.classify, text)
            engine.apply_ai_emotion(
                scores,
                weight=self.config.get("ai_weight", 0.15),
            )
        except Exception as e:
            logger.warning(f"[EmotionLNN] AI 情绪反馈失败: {e}")