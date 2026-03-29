# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : memory_reader.py
# @Desc    : 阅读理解模块
"""
根据 question_type 选择专用 prompt，支持 CoT 两步回答。
"""

import json
import logging
from config import AtlasConfig
from llm_client import LLMClient
from memory_retriever import RetrievedSession

logger = logging.getLogger("atlas.reader")

# 每种题型的专用指令
TYPE_TIPS = {
    "single-session-user":
        "Focus on specific info the USER mentioned. Note exact details.",
    "single-session-assistant":
        "Focus on info the ASSISTANT provided (recommendations, explanations).",
    "single-session-preference":
        "Identify user preferences expressed implicitly or explicitly.",
    "multi-session":
        "Synthesize info from MULTIPLE sessions. List all relevant pieces first.",
    "knowledge-update":
        "User info may have CHANGED over time. Always prefer the MOST RECENT data.",
    "temporal-reasoning":
        "Pay close attention to dates, timestamps, and chronological order of events.",
}

ABSTAIN_NOTE = (
    "IMPORTANT: If the history does NOT contain the needed info, "
    "say \"I don't have that information.\" Do NOT guess."
)


class MemoryReader:

    def __init__(self, cfg: AtlasConfig, llm: LLMClient):
        self.cfg = cfg
        self.llm = llm

    def answer(self, question: str, question_date: str,
               question_type: str,
               sessions: list[RetrievedSession]) -> str:
        context = self._format(sessions)
        sys_prompt = self._system_prompt(question_type, question_date)

        if self.cfg.reading_method == "cot":
            return self._cot(sys_prompt, context, question, question_date)
        return self._direct(sys_prompt, context, question, question_date)

    # ---- formatting ----

    @staticmethod
    def _format(sessions: list[RetrievedSession]) -> str:
        parts = []
        for s in sessions:
            sd = {"session_id": s.session_id, "date": s.date, "conversation": []}
            for r in s.rounds:
                turn = {}
                if r["user_msg"]:
                    turn["user"] = r["user_msg"]
                if r["assistant_msg"]:
                    turn["assistant"] = r["assistant_msg"]
                sd["conversation"].append(turn)
            parts.append(json.dumps(sd, ensure_ascii=False))
        return "\n\n".join(parts)

    @staticmethod
    def _system_prompt(qtype: str, qdate: str) -> str:
        base = (f"You are a helpful assistant with access to the user's past "
                f"conversation history. Today's date is {qdate}.")
        tip = TYPE_TIPS.get(qtype, "")
        return f"{base}\n{tip}\n{ABSTAIN_NOTE}"

    # ---- reading strategies ----

    def _cot(self, sys_prompt, context, question, qdate):
        # Step 1: Evidence extraction
        evidence = self.llm.chat([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content":
                f"Extract ALL relevant evidence for this question.\n\n"
                f"Question ({qdate}): {question}\n\n"
                f"History:\n{context}\n\n"
                f"For each piece, note: session ID, date, content.\nEvidence:"},
        ], max_tokens=1024)

        # Step 2: Answer synthesis
        answer = self.llm.chat([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content":
                f"Answer concisely based on the evidence.\n\n"
                f"Question ({qdate}): {question}\n\n"
                f"Evidence:\n{evidence}\n\nAnswer:"},
        ], max_tokens=512)
        return answer

    def _direct(self, sys_prompt, context, question, qdate):
        return self.llm.chat([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content":
                f"Answer concisely based on the history.\n\n"
                f"Question ({qdate}): {question}\n\n"
                f"History:\n{context}\n\nAnswer:"},
        ], max_tokens=512)
