# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : run_answer.py
# @Desc    : 从已构建的记忆库中检索并回答问题
"""
前提: 已运行 run_build.py 构建好记忆库
输出: JSONL 文件，每行 {"question_id": ..., "hypothesis": ...}

Usage:
    python -m run_answer \
        --data_file data/longmemeval_s_cleaned.json \
        --store_dir ./atlas_store \
        --output_file results.jsonl \
        --question_workers 8
"""

import json, os, time, argparse, logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import AtlasConfig
from llm_client import LLMClient, EmbeddingClient
from memory_store import MemoryStore
from memory_retriever import MemoryRetriever
from memory_reader import MemoryReader

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("atlas.answer")


def process_one(instance: dict, retriever: MemoryRetriever,
                reader: MemoryReader) -> dict:
    qid = instance["question_id"]
    question = instance["question"]
    qdate = instance["question_date"]
    qtype = instance.get("question_type", "")

    sessions = retriever.retrieve(
        question=question,
        question_date=qdate,
        haystack_sessions=instance["haystack_sessions"],
        haystack_dates=instance["haystack_dates"],
        haystack_session_ids=instance["haystack_session_ids"],
    )

    answer = reader.answer(question, qdate, qtype, sessions)
    return {"question_id": qid, "hypothesis": answer}


def main():
    p = argparse.ArgumentParser(description="ATLAS: Answer questions from memory")
    p.add_argument("--data_file", required=True)
    p.add_argument("--store_dir", default="./atlas_store")
    p.add_argument("--output_file", default="atlas_results.jsonl")
    p.add_argument("--embed_server", default="http://localhost:8100")
    p.add_argument("--model", default="gpt-4o-2024-08-06")
    p.add_argument("--llm_base_url", default="https://api.openai.com/v1")
    p.add_argument("--reading", default="cot", choices=["direct", "cot"])
    p.add_argument("--top_k", type=int, default=15)
    p.add_argument("--no_temporal", action="store_true")
    p.add_argument("--no_rerank", action="store_true")
    p.add_argument("--question_workers", type=int, default=8)
    p.add_argument("--llm_workers", type=int, default=16)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    args = p.parse_args()

    cfg = AtlasConfig(
        store_dir=args.store_dir,
        llm_model=args.model,
        llm_base_url=args.llm_base_url,
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        embed_server_url=args.embed_server,
        reading_method=args.reading,
        top_k_final=args.top_k,
        enable_temporal_filter=not args.no_temporal,
        enable_reranking=not args.no_rerank,
        llm_workers=args.llm_workers,
        question_workers=args.question_workers,
    )

    # Verify store exists
    store = MemoryStore(cfg.store_dir)
    stats = store.stats()
    logger.info(f"Store stats: {stats}")
    if stats["sessions"] == 0:
        logger.error("Memory store is empty! Run `run_build.py` first.")
        return

    # Init components
    llm = LLMClient(cfg)
    embedder = EmbeddingClient(cfg)
    retriever = MemoryRetriever(cfg, store, llm, embedder)
    reader = MemoryReader(cfg, llm)

    # Load data
    logger.info(f"Loading {args.data_file}")
    with open(args.data_file) as f:
        data = json.load(f)
    end = args.end or len(data)
    data = data[args.start:end]
    logger.info(f"Processing questions {args.start}..{args.start+len(data)}")

    # Clear output
    if os.path.exists(args.output_file):
        os.remove(args.output_file)

    # Concurrent question processing
    results = [None] * len(data)
    done, t0 = 0, time.time()

    with ThreadPoolExecutor(max_workers=cfg.question_workers) as pool:
        future_map = {
            pool.submit(process_one, inst, retriever, reader): i
            for i, inst in enumerate(data)
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                qid = data[idx]["question_id"]
                logger.error(f"Error on {qid}: {e}")
                results[idx] = {"question_id": qid, "hypothesis": "Error."}
            done += 1
            if done % 20 == 0 or done == len(data):
                elapsed = time.time() - t0
                speed = elapsed / done
                eta = speed * (len(data) - done)
                logger.info(
                    f"Progress: {done}/{len(data)} | "
                    f"{speed:.1f}s/q | ETA {eta:.0f}s"
                )

    # Write in order
    with open(args.output_file, "w") as f:
        for r in results:
            if r:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    logger.info(f"Done! {len(data)} questions in {elapsed:.1f}s "
                f"({elapsed/len(data):.1f}s/q)")
    logger.info(f"Output: {args.output_file}")

    llm.close()
    embedder.close()


if __name__ == "__main__":
    main()
