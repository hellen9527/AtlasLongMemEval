# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : config.py
# @Desc    : 全局配置，所有模块共享
from dataclasses import dataclass


@dataclass
class AtlasConfig:
    # ---- Storage ----
    store_dir: str = "./atlas_store"       # 本地持久化根目录

    # ---- LLM ----
    llm_model: str = "llm_models_file/qwen3-0.6b"
    llm_base_url: str = "http://127.0.0.1:12345/v1/chat/completions"
    ds_base_url: str = "https://api.deepseek.com/chat/completions"
    api_key: str = "custom-llm"  # 若为空则读 OPENAI_API_KEY 环境变量
    ds_llm_model: str = "deepseek-chat"
    ds_api_key: str = "sk-048c57f976c547f4836d237cf097a442"

    # ---- Embedding ----
    embed_server_url: str = "http://127.0.0.1:8710"
    embedding_dim: int = 768               # bge-base = 768

    # ---- Indexing ----
    extract_facts: bool = True
    max_facts_per_round: int = 5

    # ---- Retrieval ----
    top_k_semantic: int = 30
    top_k_bm25: int = 30
    top_k_final: int = 15
    enable_temporal_filter: bool = True
    enable_reranking: bool = True

    # ---- Reading ----
    reading_method: str = "cot"            # "direct" | "cot"

    # ---- Concurrency ----
    llm_workers: int = 16
    question_workers: int = 8
    fact_workers: int = 1
