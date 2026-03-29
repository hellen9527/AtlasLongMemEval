# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : run_build.py
# @Desc    : 构建记忆库（独立运行）
"""
读取 LongMemEval JSON → 去重 → 提取 facts → 计算 embedding → 存入本地
支持断点续跑，已完成的 session 会自动跳过。

Usage:
    python -m run_build \
        --data_file data/longmemeval_s_cleaned.json \
        --store_dir ./atlas_store \
        --embed_server http://127.0.0.1:8710
"""
import os
import logging
import argparse
from config import AtlasConfig
from memory_store import MemoryStore
from memory_builder import MemoryBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    p = argparse.ArgumentParser(description="ATLAS: Build memory store")
    p.add_argument("--data_file", default="./data/longmemeval_s_cleaned.json",
                   help="LongMemEval JSON file")
    p.add_argument("--store_dir", default="./atlas_store")
    p.add_argument("--embed_server", default="http://127.0.0.1:8710")
    p.add_argument("--llm_base_url", default="http://127.0.0.1:12345/v1/chat/completions")
    p.add_argument("--model", default="llm_models_file/qwen3-0.6b")
    p.add_argument("--no_facts", action="store_true")
    p.add_argument("--fact_workers", type=int, default=20)
    p.add_argument("--llm_workers", type=int, default=16)
    args = p.parse_args()

    cfg = AtlasConfig(
        store_dir=args.store_dir,
        llm_model=args.model,
        llm_base_url=args.llm_base_url,
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        embed_server_url=args.embed_server,
        extract_facts=not args.no_facts,
        fact_workers=args.fact_workers,
        llm_workers=args.llm_workers,
    )

    builder = MemoryBuilder(cfg)
    try:
        builder.build_from_file(args.data_file)
    finally:
        builder.close()

    print("\n✅ Memory store built successfully!")
    print(f"   Location: {args.store_dir}")
    store = MemoryStore(args.store_dir)
    stats = store.stats()
    for k, v in stats.items():
        print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
