# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : memory_builder.py
# @Desc    : 记忆库构建器
"""
扫描数据 → 去重 → 解析 rounds → 提取 facts → 计算 embedding → 写入 store
全部支持断点续跑（已完成的 session 会跳过）
"""
import json
import time
import logging
from tqdm import tqdm
from config import AtlasConfig
from memory_store import MemoryStore
from llm_client import LLMClient, EmbeddingClient
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger("atlas.builder")


class MemoryBuilder:

    def __init__(self, cfg: AtlasConfig):
        self.cfg = cfg
        self.store = MemoryStore(cfg.store_dir)
        self.llm = LLMClient(cfg)
        self.embedder = EmbeddingClient(cfg)

    def build_from_file(self, data_file: str):
        """从 LongMemEval JSON 文件构建记忆库 (一次性)."""
        logger.info(f"Loading {data_file}")
        with open(data_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Step 1: 扫描并去重 session
        unique = {}  # hash -> turns
        for inst in data:
            for turns in inst["haystack_sessions"]:
                h = self.store.hash_session(turns)
                if h not in unique:
                    unique[h] = turns

        logger.info(f"Total unique sessions: {len(unique)}")
        logger.info(f"Store stats before build: {self.store.stats()}")

        # Step 2: 解析 rounds（跳过已存在的）
        self._step_parse(unique)

        # Step 3: Fact extraction（跳过已完成的）
        if self.cfg.extract_facts:
            self._step_facts(unique)

        # Step 4: Embedding（跳过已完成的）
        self._step_embed(unique)

        logger.info(f"Build complete! Store stats: {self.store.stats()}")

    # ---- Step 2: Parse ----

    def _step_parse(self, unique: dict):
        logger.info("Step 1/3: Parsing sessions into rounds...")
        new = 0
        for h, turns in tqdm(unique.items()):
            if not self.store.has_session(h):
                self.store.save_session_rounds(h, turns)
                new += 1
        logger.info(f"  Parsed {new} new sessions (skipped {len(unique)-new})")

    # ---- Step 3: Fact Extraction ----

    def _step_facts(self, unique: dict):
        logger.info("Step 2/3: Extracting facts (concurrent)...")
        # Collect tasks: sessions that need fact extraction
        tasks = []
        for h in tqdm(unique, desc="facts, load_rounds"):
            if self.store.has_facts(h):
                continue
            rounds = self.store.load_rounds(h)
            for r in rounds:
                if len(r["user_msg"]) + len(r["assistant_msg"]) > 30:
                    tasks.append((h, r["round_idx"], r["user_msg"], r["assistant_msg"]))

        if not tasks:
            logger.info("  All facts already extracted, skipping.")
            return

        logger.info(f"  {len(tasks)} rounds to process")
        done, t0 = 0, time.time()

        # Track which sessions have all their facts done
        session_round_counts = {}
        session_done_counts = {}
        for h in tqdm(unique, desc="fact2, debug"):
            if not self.store.has_facts(h):
                rounds = self.store.load_rounds(h)
                total = sum(1 for r in rounds
                            if len(r["user_msg"]) + len(r["assistant_msg"]) > 30)
                session_round_counts[h] = total
                session_done_counts[h] = 0

        def extract_one(task):
            h, ridx, umsg, amsg = task
            prompt = (
                f"Extract key facts (max {self.cfg.max_facts_per_round}). "
                f"Focus on: personal info, preferences, events, decisions, plans.\n\n"
                f"User: {umsg}\nAssistant: {amsg}\n\nFacts (one per line):"
            )
            resp = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=200)
            facts = []
            if resp:
                facts = [
                    l.strip("- •·").strip()
                    for l in resp.split("\n")
                    if l.strip() and len(l.strip()) > 5
                ][:self.cfg.max_facts_per_round]
            self.store.save_facts(h, ridx, facts)
            return h

        with ThreadPoolExecutor(max_workers=self.cfg.fact_workers) as pool:
            futures = [pool.submit(extract_one, t) for t in tasks]
            for f in as_completed(futures):
                h = f.result()
                done += 1
                if h in session_done_counts:
                    session_done_counts[h] += 1
                    if session_done_counts[h] >= session_round_counts.get(h, 0):
                        self.store.set_session_status(h, "facts_done")
                if done % 5 == 0:
                    elapsed = time.time() - t0
                    logger.info(f"  Facts: {done}/{len(tasks)} "
                                f"({elapsed:.0f}s, "
                                f"~{elapsed/done*(len(tasks)-done):.0f}s left)")

        # Mark remaining sessions as facts_done
        for h in session_done_counts:
            self.store.set_session_status(h, "facts_done")

        logger.info(f"  Facts done in {time.time()-t0:.1f}s")

    # ---- Step 4: Embedding ----

    def _step_embed(self, unique: dict):
        logger.info("Step 3/3: Computing embeddings...")
        todo = [h for h in unique if not self.store.has_embeddings(h)]
        if not todo:
            logger.info("  All embeddings cached, skipping.")
            return

        logger.info(f"  {len(todo)} sessions to embed")
        t0 = time.time()

        # Collect all texts, batch embed, then split back
        all_texts = []
        session_offsets = []  # (hash, start, end) in all_texts
        for h in todo:
            rounds = self.store.load_rounds(h)
            start = len(all_texts)
            for r in rounds:
                all_texts.append(r["full_text"])
            session_offsets.append((h, start, len(all_texts)))

        if all_texts:
            logger.info(f"  Embedding {len(all_texts)} round texts...")
            all_embs = self.embedder.embed(all_texts, batch_size=512)

            for h, start, end in session_offsets:
                emb_slice = all_embs[start:end]
                self.store.save_embeddings(h, emb_slice)
                self.store.set_session_status(h, "embed_done")

        logger.info(f"  Embeddings done in {time.time()-t0:.1f}s")

    def close(self):
        pass
