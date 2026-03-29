# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : memory_store.py
# @Desc    : 本地持久化存储层
"""
存储结构:
  {store_dir}/
    atlas.db            — SQLite: sessions, rounds, facts 元数据
    embeddings/
      {content_hash}.npy — 每个 unique session 的 round embeddings

设计原则:
  - content_hash 是 session 内容的 MD5，用于全局去重
  - 同一 session 内容在不同 question 中只存一份
  - embedding 按 session 粒度存成 .npy 文件，加载快
  - 所有写入都有 INSERT OR IGNORE，支持断点续跑
"""

import json
import hashlib
import sqlite3
import logging
import numpy as np
from pathlib import Path
from typing import Optional


logger = logging.getLogger("atlas.store")


def _hash_session(turns: list[dict]) -> str:
    raw = json.dumps(turns, ensure_ascii=False, sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()


class MemoryStore:
    """本地持久化记忆库"""

    def __init__(self, store_dir: str):
        self.root = Path(store_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "embeddings").mkdir(exist_ok=True)
        self.db_path = self.root / "atlas.db"
        self._init_db()

    # ---- schema ----

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    content_hash TEXT PRIMARY KEY,
                    num_rounds   INTEGER,
                    status       TEXT DEFAULT 'parsed'
                    -- status: parsed → facts_done → embed_done
                );

                CREATE TABLE IF NOT EXISTS rounds (
                    content_hash TEXT,
                    round_idx    INTEGER,
                    user_msg     TEXT,
                    assistant_msg TEXT,
                    has_answer   INTEGER DEFAULT 0,
                    text_key     TEXT,
                    PRIMARY KEY (content_hash, round_idx)
                );

                CREATE TABLE IF NOT EXISTS facts (
                    content_hash TEXT,
                    round_idx    INTEGER,
                    fact_idx     INTEGER,
                    fact_text    TEXT,
                    PRIMARY KEY (content_hash, round_idx, fact_idx)
                );
            """)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    # ---- session-level ops ----

    @staticmethod
    def hash_session(turns: list[dict]) -> str:
        return _hash_session(turns)

    def has_session(self, content_hash: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE content_hash=?", (content_hash,)
            ).fetchone()
        return row is not None

    def get_session_status(self, content_hash: str) -> Optional[str]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT status FROM sessions WHERE content_hash=?", (content_hash,)
            ).fetchone()
        return row[0] if row else None

    def set_session_status(self, content_hash: str, status: str):
        with self._conn() as conn:
            conn.execute(
                "UPDATE sessions SET status=? WHERE content_hash=?",
                (status, content_hash),
            )

    # ---- write: parse session into rounds ----

    def save_session_rounds(self, content_hash: str, turns: list[dict]):
        """解析 session turns 为 rounds 并存入 DB."""
        rounds = self._parse_rounds(turns)
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (content_hash, num_rounds, status) "
                "VALUES (?, ?, 'parsed')",
                (content_hash, len(rounds)),
            )
            for i, r in enumerate(rounds):
                text_key = self._build_text_key(r)
                conn.execute(
                    "INSERT OR IGNORE INTO rounds "
                    "(content_hash, round_idx, user_msg, assistant_msg, has_answer, text_key) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (content_hash, i, r["user_msg"], r["assistant_msg"],
                     int(r["has_answer"]), text_key),
                )

    def _parse_rounds(self, turns: list[dict]) -> list[dict]:
        rounds = []
        j = 0
        while j < len(turns):
            user_msg, asst_msg, has_ans = "", "", False
            if j < len(turns) and turns[j].get("role") == "user":
                user_msg = turns[j].get("content", "")
                has_ans = turns[j].get("has_answer", False)
                j += 1
            if j < len(turns) and turns[j].get("role") == "assistant":
                asst_msg = turns[j].get("content", "")
                has_ans = has_ans or turns[j].get("has_answer", False)
                j += 1
            if user_msg or asst_msg:
                rounds.append({
                    "user_msg": user_msg,
                    "assistant_msg": asst_msg,
                    "has_answer": has_ans,
                })
        return rounds

    @staticmethod
    def _build_text_key(r: dict) -> str:
        parts = []
        if r["user_msg"]:
            parts.append(f"User: {r['user_msg']}")
        if r["assistant_msg"]:
            parts.append(f"Assistant: {r['assistant_msg']}")
        return "\n".join(parts)

    # ---- write/read: facts ----

    def save_facts(self, content_hash: str, round_idx: int, facts: list[str]):
        with self._conn() as conn:
            for i, fact in enumerate(facts):
                conn.execute(
                    "INSERT OR IGNORE INTO facts "
                    "(content_hash, round_idx, fact_idx, fact_text) VALUES (?,?,?,?)",
                    (content_hash, round_idx, i, fact),
                )

    def get_facts(self, content_hash: str, round_idx: int) -> list[str]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT fact_text FROM facts "
                "WHERE content_hash=? AND round_idx=? ORDER BY fact_idx",
                (content_hash, round_idx),
            ).fetchall()
        return [r[0] for r in rows]

    def has_facts(self, content_hash: str) -> bool:
        """Check if facts have been extracted for this session."""
        status = self.get_session_status(content_hash)
        return status in ("facts_done", "embed_done")

    # ---- write/read: embeddings (numpy files) ----

    def save_embeddings(self, content_hash: str, embeddings: np.ndarray):
        path = self.root / "embeddings" / f"{content_hash}.npy"
        np.save(str(path), embeddings)

    def load_embeddings(self, content_hash: str) -> Optional[np.ndarray]:
        path = self.root / "embeddings" / f"{content_hash}.npy"
        if path.exists():
            return np.load(str(path))
        return None

    def has_embeddings(self, content_hash: str) -> bool:
        return (self.root / "embeddings" / f"{content_hash}.npy").exists()

    # ---- read: load rounds for a session ----

    def load_rounds(self, content_hash: str) -> list[dict]:
        """Load all rounds for a session from DB."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT round_idx, user_msg, assistant_msg, has_answer, text_key "
                "FROM rounds WHERE content_hash=? ORDER BY round_idx",
                (content_hash,),
            ).fetchall()
        results = []
        for ridx, umsg, amsg, has_ans, text_key in rows:
            facts = self.get_facts(content_hash, ridx)
            full_text = text_key
            if facts:
                full_text += "\n[Facts]: " + " | ".join(facts)
            results.append({
                "round_idx": ridx,
                "user_msg": umsg,
                "assistant_msg": amsg,
                "has_answer": bool(has_ans),
                "text_key": text_key,
                "facts": facts,
                "full_text": full_text,
            })
        return results

    # ---- stats ----

    def stats(self) -> dict:
        with self._conn() as conn:
            n_sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            n_rounds = conn.execute("SELECT COUNT(*) FROM rounds").fetchone()[0]
            n_facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            n_parsed = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE status='parsed'"
            ).fetchone()[0]
            n_facts_done = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE status='facts_done'"
            ).fetchone()[0]
            n_embed_done = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE status='embed_done'"
            ).fetchone()[0]
        n_emb_files = len(list((self.root / "embeddings").glob("*.npy")))
        return {
            "sessions": n_sessions,
            "rounds": n_rounds,
            "facts": n_facts,
            "status_parsed": n_parsed,
            "status_facts_done": n_facts_done,
            "status_embed_done": n_embed_done,
            "embedding_files": n_emb_files,
        }
