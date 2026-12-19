import json
import math
import time
import threading
from pathlib import Path

from .classifier import Classifier


EMOTIONS = ["喜", "怒", "哀", "惧", "恶", "爱", "欲"]

# 评分重点阈值：相似度超过它，才认为这句话明确流露了该情绪
FOCUS_THRESHOLD = 0.435

DEFAULT_VALUES = {
    "喜": 0.0,
    "怒": 0.0,
    "哀": 0.0,
    "惧": 0.0,
    "恶": 0.0,
    "爱": 0.25,
    "欲": 0.1,
}

DEFAULT_TAU = {
    "喜": 900,
    "怒": 900,
    "哀": 19600,
    "惧": 1800,
    "恶": 7200,
    "爱": 604800,
    "欲": 2400,
}

EMOTION_PROMPT_NAME = {
    "喜": "轻快",
    "怒": "恼火",
    "哀": "低落",
    "惧": "不安",
    "恶": "排斥",
    "爱": "依恋与温暖",
    "欲": "黏人冲动",
}

# 用户情绪 → AI 自身的共鸣映射
USER_TO_AI_MAP = {
    "喜": {"喜": 0.4, "爱": 0.01},
    "怒": {"怒": 0.2, "哀": 0.5, "惧": 0.1},
    "哀": {"哀": 0.7, "爱": 0.003, "惧": 0.1},
    "惧": {"惧": 0.4, "哀": 0.4, "爱": 0.002},
    "恶": {"恶": 0.2, "哀": 0.4, "怒": 0.2},
    "爱": {"爱": 0.056, "喜": 0.2, "欲": 0.1},
    "欲": {"欲": 0.2, "爱": 0.004},
}


class EmotionEngine:
    def __init__(self, state_file="emotion_state.json", config=None):
        self.state_file = Path(state_file)
        self.config = config or {}
        self.tau = self.config.get("tau", DEFAULT_TAU)
        self.defaults = self.config.get("defaults", DEFAULT_VALUES)
        self.focus_threshold = self.config.get("focus_threshold", FOCUS_THRESHOLD)
        self.lock = threading.Lock()
        self.state = self._load()

    def _load(self):
        if self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "last_update": time.time(),
            "values": dict(self.defaults),
        }

    def _save(self):
        self.state_file.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def decay(self, now=None):
        now = now or time.time()
        last = self.state.get("last_update", now)
        dt = max(0.0, now - last)

        for emo in EMOTIONS:
            tau = self.tau.get(emo, 3600)
            self.state["values"][emo] *= math.exp(-dt / tau)

        self.state["last_update"] = now

    def apply_user_emotion(self, scores, weight=0.6):
        with self.lock:
            self.decay()

            triggered = []

            for emo, sim in scores.items():
                if sim <= self.focus_threshold:
                    continue

                mapping = USER_TO_AI_MAP.get(emo, {})
                if not mapping:
                    continue

                triggered.append(emo)

                for target, ratio in mapping.items():
                    old = self.state["values"][target]
                    delta = ratio * sim * weight
                    self.state["values"][target] = min(
                        1.0, old + delta * (1.0 - old)
                    )

            self._save()
            return triggered

    def apply_ai_emotion(self, scores, weight=0.15):
        with self.lock:
            self.decay()

            for emo, sim in scores.items():
                if sim > self.focus_threshold:
                    old = self.state["values"][emo]
                    delta = (sim - self.focus_threshold) * weight
                    self.state["values"][emo] = min(
                        1.0, old + delta * (1.0 - old)
                    )

            self._save()

    def build_prompt(self):
        with self.lock:
            self.decay()
            self._save()

            # 支持多个重叠情绪：取最强的前 4 个
            active = [
                (emo, val)
                for emo, val in self.state["values"].items()
                if val >= 0.2
            ]
            active.sort(key=lambda x: x[1], reverse=True)
            active = active[:4]

            if not active:
                return ""

            names = []
            guides = []

            for emo, val in active:
                strength = "较强" if val >= 0.65 else "轻微"
                show_name = EMOTION_PROMPT_NAME.get(emo, emo)
                names.append(f"{strength}{show_name}")

                if emo in ("哀", "惧"):
                    guides.append("语气偏低落或谨慎，回复更短，不强行开玩笑")
                elif emo in ("喜", "爱"):
                    guides.append("语气偏暖，愿意靠近，但保持克制")
                elif emo in ("怒", "恶"):
                    guides.append("语气认真、克制，不攻击，不阴阳怪气")
                elif emo == "欲":
                    guides.append("表达略黏人，但不越界")

            guides = list(dict.fromkeys(guides))

            return (
                "【内部情绪底色】"
                + "、".join(names)
                + "。回复时自然受此影响；多个情绪重叠时按底色处理，"
                "不要直接报出情绪词，不要过度戏剧化，不要解释这条提示。"
                + "；".join(guides)
                + "。"
            )

    def get_values(self):
        with self.lock:
            self.decay()
            self._save()
            return dict(self.state["values"])


def main():
    print("正在初始化本地情绪引擎...")
    classifier = Classifier()
    engine = EmotionEngine()

    print("正在准备情绪向量，首次运行会调用 bge-m3...")
    classifier.prepare()
    print("准备完成。\n")

    while True:
        user_text = input("用户说的话（输入 exit 退出）> ").strip()
        if user_text.lower() == "exit":
            break

        user_scores = classifier.classify(user_text)
        triggered_user = engine.apply_user_emotion(user_scores)

        print("用户评分：", {k: round(v, 3) for k, v in user_scores.items()})
        print("用户触发情绪：", triggered_user if triggered_user else "未达到阈值")

        ai_text = input("AI 的回复 > ").strip()
        ai_scores = classifier.classify(ai_text)
        engine.apply_ai_emotion(ai_scores)

        print("AI 评分：", {k: round(v, 3) for k, v in ai_scores.items()})
        print("当前状态：", {k: round(v, 3) for k, v in engine.get_values().items()})
        print("下一轮注入：", engine.build_prompt() or "（无）")
        print("-" * 40)


if __name__ == "__main__":
    main()