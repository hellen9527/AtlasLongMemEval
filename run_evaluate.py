# -*- coding: utf-8 -*-
# @Time    : 2026/3/28 16:04
# @Author  : rain.li
# @File    : run_evaluate.py
# @Desc    : 评测 ATLAS 输出
"""
两种模式:
  1. 内置 quick eval (LLM-as-judge, 并发)
  2. 调用 LongMemEval 官方脚本

Usage:
    # Quick eval (独立，无需官方仓库)
    python -m run_evaluate \
        --hypothesis results.jsonl \
        --gold data/longmemeval_s_cleaned.json \
        --judge_model gpt-4o \
        --workers 16

    # 或者用官方脚本
    cd LongMemEval/src/evaluation
    python evaluate_qa.py gpt-4o ../../results.jsonl ../../data/longmemeval_s_cleaned.json
"""

import json, os, time, argparse, logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("atlas.eval")


def judge_one(qid, question, gold_answer, hypothesis,
              judge_model, api_key, base_url) -> dict:
    """Use LLM to judge if hypothesis correctly answers the question."""
    prompt = (
        f"Evaluate if the hypothesis correctly answers the question "
        f"based on the expected answer.\n\n"
        f"Question: {question}\n"
        f"Expected Answer: {gold_answer}\n"
        f"Hypothesis: {hypothesis}\n\n"
        f"Is the hypothesis correct? Answer YES or NO, then briefly explain."
    )
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 100,
    }

    with httpx.Client(timeout=60) as client:
        for attempt in range(3):
            try:
                r = client.post(f"{base_url}/chat/completions",
                                headers=headers, json=payload)
                if r.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                verdict = r.json()["choices"][0]["message"]["content"].strip()
                is_correct = verdict.upper().startswith("YES")
                return {"question_id": qid, "correct": is_correct, "verdict": verdict}
            except Exception as e:
                logger.warning(f"Judge error on {qid}: {e}")
                time.sleep(2 ** attempt)
    return {"question_id": qid, "correct": False, "verdict": "ERROR"}


def main():
    p = argparse.ArgumentParser(description="ATLAS: Evaluate results")
    p.add_argument("--hypothesis", required=True, help="JSONL file from run_answer")
    p.add_argument("--gold", required=True, help="LongMemEval JSON file")
    p.add_argument("--judge_model", default="gpt-4o")
    p.add_argument("--llm_base_url", default="https://api.openai.com/v1")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--output_log", default=None,
                   help="Save detailed judge log (default: hypothesis + '.eval.jsonl')")
    args = p.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    log_file = args.output_log or args.hypothesis + ".eval.jsonl"

    # Load gold data
    with open(args.gold) as f:
        gold_data = json.load(f)
    gold_map = {item["question_id"]: item for item in gold_data}

    # Load hypotheses
    hyps = []
    with open(args.hypothesis) as f:
        for line in f:
            if line.strip():
                hyps.append(json.loads(line))
    logger.info(f"Evaluating {len(hyps)} predictions against {len(gold_map)} gold")

    # Concurrent judging
    judgments = []
    done, t0 = 0, time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for h in hyps:
            qid = h["question_id"]
            if qid not in gold_map:
                continue
            gold = gold_map[qid]
            f = pool.submit(
                judge_one, qid, gold["question"], gold["answer"],
                h["hypothesis"], args.judge_model, api_key, args.llm_base_url,
            )
            futures[f] = qid

        for f in as_completed(futures):
            judgments.append(f.result())
            done += 1
            if done % 50 == 0:
                logger.info(f"  Judged: {done}/{len(futures)}")

    # Save detailed log
    with open(log_file, "w") as f:
        for j in judgments:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    logger.info(f"Detailed log saved to {log_file}")

    # Compute metrics
    type_stats = {}
    total_correct, total = 0, 0
    for j in judgments:
        qid = j["question_id"]
        gold = gold_map.get(qid, {})
        qtype = gold.get("question_type", "unknown")
        # Handle abstention
        if qid.endswith("_abs"):
            qtype = "abstention"

        type_stats.setdefault(qtype, {"correct": 0, "total": 0})
        type_stats[qtype]["total"] += 1
        total += 1
        if j["correct"]:
            type_stats[qtype]["correct"] += 1
            total_correct += 1

    # Print report
    print(f"\n{'='*65}")
    print(f"  ATLAS Evaluation Report")
    print(f"  Model: {args.judge_model} | Questions: {total}")
    print(f"{'='*65}")
    print(f"  {'Category':<30s} {'Correct':>8s} {'Total':>6s} {'Acc':>8s}")
    print(f"  {'-'*54}")
    for qtype in sorted(type_stats.keys()):
        s = type_stats[qtype]
        acc = s["correct"] / s["total"] * 100 if s["total"] > 0 else 0
        print(f"  {qtype:<30s} {s['correct']:>8d} {s['total']:>6d} {acc:>7.1f}%")
    print(f"  {'-'*54}")
    overall = total_correct / total * 100 if total > 0 else 0
    print(f"  {'OVERALL':<30s} {total_correct:>8d} {total:>6d} {overall:>7.1f}%")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
