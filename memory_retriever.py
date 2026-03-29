# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : memory_retriever.py
# @Desc    : 多策略检索 + RRF 融合
"""
从 MemoryStore 中加载数据，为一个 question 构建临时索引并检索。
"""
import re
import logging
import numpy as np
from config import AtlasConfig
from memory_store import MemoryStore
from dataclasses import dataclass, field
from llm_client import LLMClient, EmbeddingClient


logger = logging.getLogger("atlas.retriever")


@dataclass
class RetrievedSession:
    """检索到的 session，带所有 round 数据，供 Reader 使用"""
    session_id: str
    date: str
    rounds: list = field(default_factory=list)  # list[dict]
    score: float = 0.0


class MemoryRetriever:

    def __init__(self, cfg: AtlasConfig, store: MemoryStore,
                 llm: LLMClient, embedder: EmbeddingClient):
        self.cfg = cfg
        self.store = store
        self.llm = llm
        self.embedder = embedder

    def retrieve(self, question: str, question_date: str,
                 haystack_sessions: list, haystack_dates: list,
                 haystack_session_ids: list) -> list[RetrievedSession]:
        """
        为一个 question 构建临时索引并检索 top-k sessions.

        Args:
            question: 问题文本
            question_date: 问题日期
            haystack_*: 从 LongMemEval 实例中取出的三个列表
        Returns:
            排序好的 RetrievedSession 列表
        """
        # 1. 从 store 加载数据, 构建临时索引
        round_entries = []  # flat list, 每个元素是一个 round 信息
        session_map = {}    # session_id -> {date, content_hash, rounds}

        for turns, date, sid in zip(
            haystack_sessions, haystack_dates, haystack_session_ids
        ):
            sid = str(sid)
            h = self.store.hash_session(turns)
            rounds = self.store.load_rounds(h)
            embs = self.store.load_embeddings(h)

            session_map[sid] = {"date": date, "hash": h, "rounds": rounds}

            for i, r in enumerate(rounds):
                entry = {
                    "global_idx": len(round_entries),
                    "session_id": sid,
                    "date": date,
                    "round": r,
                    "embedding": embs[i] if embs is not None and i < len(embs) else None,
                    "text": f"[Date: {date}]\n{r['full_text']}",
                }
                round_entries.append(entry)

        if not round_entries:
            return []

        # 2. 构建 embedding 矩阵
        emb_matrix = np.array(
            [e["embedding"] if e["embedding"] is not None
             else np.zeros(self.cfg.embedding_dim)
             for e in round_entries],
            dtype=np.float32,
        )

        # 3. 构建 BM25
        bm25 = self._build_bm25([e["text"] for e in round_entries])

        # 4. Time-aware query expansion
        time_range, expanded_query = None, question
        if self.cfg.enable_temporal_filter:
            time_range, expanded_query = self._time_expand(question, question_date)

        # 5. 三路检索
        sem_scores = self._semantic(expanded_query, emb_matrix)
        bm25_scores = self._bm25(expanded_query, bm25)
        time_scores = self._temporal(round_entries, time_range)

        # 6. RRF 融合
        round_scores = self._rrf([sem_scores, bm25_scores, time_scores])

        # 7. Round → Session 聚合 (NDCG)
        session_scores = {}
        for ridx, score in round_scores.items():
            sid = round_entries[ridx]["session_id"]
            session_scores.setdefault(sid, []).append(score)
        for sid in session_scores:
            sc = sorted(session_scores[sid], reverse=True)
            session_scores[sid] = sum(s / np.log2(i + 2) for i, s in enumerate(sc))

        # 8. (Optional) LLM reranking
        if self.cfg.enable_reranking:
            session_scores = self._rerank(
                question, question_date, session_scores, session_map
            )

        # 9. 返回 top-k
        sorted_sids = sorted(session_scores, key=lambda s: -session_scores[s])
        results = []
        for sid in sorted_sids[:self.cfg.top_k_final]:
            info = session_map[sid]
            results.append(RetrievedSession(
                session_id=sid,
                date=info["date"],
                rounds=info["rounds"],
                score=session_scores[sid],
            ))
        return results

    # ---- internals ----

    def _semantic(self, query, emb_matrix):
        q_emb = self.embedder.embed([query])[0]
        sims = emb_matrix @ q_emb
        top = np.argsort(-sims)[:self.cfg.top_k_semantic]
        return {int(i): float(sims[i]) for i in top}

    def _build_bm25(self, texts):
        try:
            from rank_bm25 import BM25Okapi
            tokenized = [re.findall(r'\w+', t.lower()) for t in texts]
            return BM25Okapi(tokenized)
        except ImportError:
            return None

    def _bm25(self, query, bm25_index):
        if bm25_index is None:
            return {}
        tokens = re.findall(r'\w+', query.lower())
        scores = bm25_index.get_scores(tokens)
        top = np.argsort(-scores)[:self.cfg.top_k_bm25]
        return {int(i): float(scores[i]) for i in top if scores[i] > 0}

    def _temporal(self, entries, time_range):
        if not time_range:
            return {}
        start, end = time_range
        return {
            i: (1.0 if start <= e["date"] <= end else 0.0)
            for i, e in enumerate(entries)
        }

    def _time_expand(self, query, qdate):
        prompt = (
            f"Given today's date ({qdate}) and the question, "
            f"determine if it references a time period.\n"
            f"If yes: START_DATE: YYYY-MM-DD\\nEND_DATE: YYYY-MM-DD\n"
            f"If no: NO_TIME_REFERENCE\n"
            f"Also: EXPANDED_QUERY: <rewritten query>\n\n"
            f"Question: {query}"
        )
        resp = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=150)
        tr, exp = None, query
        start_d = ""
        for line in resp.split("\n"):
            line = line.strip()
            if line.startswith("START_DATE:"):
                start_d = line.split(":", 1)[1].strip()
            if line.startswith("END_DATE:") and start_d:
                tr = (start_d, line.split(":", 1)[1].strip())
            if line.startswith("EXPANDED_QUERY:"):
                exp = line.split(":", 1)[1].strip()
        return tr, exp

    @staticmethod
    def _rrf(score_dicts, k=60):
        fused = {}
        for scores in score_dicts:
            if not scores:
                continue
            ranked = sorted(scores.items(), key=lambda x: -x[1])
            for rank, (idx, _) in enumerate(ranked):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return fused

    def _rerank(self, query, qdate, session_scores, session_map):
        candidates = sorted(session_scores, key=lambda s: -session_scores[s])
        previews = []
        for sid in candidates[:self.cfg.top_k_final * 2]:
            info = session_map.get(sid)
            if not info:
                continue
            lines = [f"Session {sid} ({info['date']})"]
            for r in info["rounds"][:2]:
                if r["user_msg"]:
                    lines.append(f"  U: {r['user_msg'][:120]}")
            previews.append("\n".join(lines))

        if not previews:
            return session_scores

        prompt = (
            f"Rank sessions by relevance. Return IDs only, one per line.\n\n"
            f"Question ({qdate}): {query}\n\nSessions:\n"
            + "\n---\n".join(previews[:20])
        )
        resp = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=200)
        reranked = dict(session_scores)
        for rank, line in enumerate(resp.split("\n")):
            m = re.search(r'(\d+)', line.strip())
            if m and m.group(1) in reranked:
                reranked[m.group(1)] += 1.0 / (rank + 1)
        return reranked
