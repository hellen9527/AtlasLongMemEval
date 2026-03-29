# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : llm_client.py
# @Desc    : 线程安全的 LLM 和 Embedding 客户端
import os, time, logging
import numpy as np
import requests
from config import AtlasConfig
from openai import OpenAI

logger = logging.getLogger("atlas.llm")


class LLMClient:
    """Thread-safe OpenAI-compatible chat client with connection pooling."""

    def __init__(self, cfg: AtlasConfig):
        self.cfg = cfg
        self.api_key = cfg.api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = cfg.llm_base_url

        self.client = OpenAI(api_key=self.api_key,
                             base_url=self.base_url)

    def chat(self, messages: list, temperature: float = 0.3,
             max_tokens: int = 1024) -> str:
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.cfg.llm_model,
            "messages": messages,
            "temperature": temperature
        }
        for attempt in range(3):
            try:
                response = requests.post(self.base_url, json=payload, headers=headers)
                response_text = response.json()["choices"][0]["message"]["content"]
                time.sleep(0.1)
                return response_text.strip()
            except Exception as e:
                logger.warning(f"LLM error (attempt {attempt+1}): {e}")
                time.sleep(2 ** attempt)
        return ""


class EmbeddingClient:
    """Calls the local BGE embedding server."""

    def __init__(self, cfg: AtlasConfig):
        self.url = cfg.embed_server_url.rstrip("/")
        # health check
        try:
            info = requests.get(f"{self.url}/health").json()
            logger.info(f"Embedding server: {info}")
        except Exception as e:
            raise ConnectionError(
                f"Cannot reach embedding server at {self.url}: {e}"
            )

    def embed(self, texts: list[str], batch_size: int = 512) -> np.ndarray:
        all_embs = []
        for i in range(0, len(texts), batch_size):
            r = requests.post(
                f"{self.url}/embedding",
                json={"texts": texts[i:i+batch_size], "normalize": True},
            )
            r.raise_for_status()
            all_embs.extend(r.json()["embeddings"])
        return np.array(all_embs, dtype=np.float32)

