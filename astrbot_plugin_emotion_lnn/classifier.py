import math
import requests


class Classifier:
    def __init__(self, base_url="http://127.0.0.1:11434", model="bge-m3"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.emotion_vectors = None

        self.descriptions = {
            "喜": "感到非常开心、快乐、喜悦、高兴的情绪",
            "怒": "感到非常愤怒、生气、恼火、暴跳如雷的情绪",
            "哀": "感到悲伤、难过、失落、想哭的情绪",
            "惧": "感到害怕、恐惧、不安、瑟瑟发抖的情绪",
            "恶": "感到厌恶、恶心、反感、排斥的情绪",
            "爱": "充满深深的爱意、喜欢、温暖、想亲近对方的情绪",
            "欲": "产生强烈的渴望、欲望、冲动、想占有或靠近的情绪",
        }

    def embed(self, text):
        url = f"{self.base_url}/api/embeddings"
        resp = requests.post(
            url,
            json={"model": self.model, "prompt": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if "embedding" not in data:
            raise RuntimeError(f"Ollama 返回异常：{data}")
        return data["embedding"]

    def cosine(self, a, b):
        dot = sum(x * y for x, y in zip(a, b))
        ma = math.sqrt(sum(x * x for x in a))
        mb = math.sqrt(sum(x * x for x in b))
        if ma == 0 or mb == 0:
            return 0.0
        return dot / (ma * mb)

    def prepare(self):
        if self.emotion_vectors is None:
            self.emotion_vectors = {
                emo: self.embed(desc)
                for emo, desc in self.descriptions.items()
            }

    def classify(self, text):
        self.prepare()
        vec = self.embed(text)
        return {
            emo: self.cosine(vec, emo_vec)
            for emo, emo_vec in self.emotion_vectors.items()
        }