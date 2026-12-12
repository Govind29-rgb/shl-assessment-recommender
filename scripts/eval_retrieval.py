"""Offline check (no LLM): does BM25 put the expected items in front of the LLM?

For each sample case, the expected set is the shortlist in the final agent turn.
The query is the user messages up to the first turn where the agent gave a shortlist.
Reports recall of the candidate set the agent shows the LLM, and plain BM25 Recall@5.

    python scripts/eval_retrieval.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent import Agent  # noqa: E402
from app.catalog import Catalog  # noqa: E402

URL_RE = re.compile(r"<(https://www\.shl\.com/[^>]+)>")


def parse_case(path: Path):
    turns = re.split(r"^### Turn \d+", path.read_text(encoding="utf-8"), flags=re.M)[1:]
    parsed = []
    for t in turns:
        user = " ".join(l[2:] for l in t.splitlines() if l.startswith("> "))
        urls = URL_RE.findall(t)
        parsed.append((user, urls))
    return parsed


def main() -> None:
    cat = Catalog.load()
    agent = Agent(cat)
    tot_cand = tot_bm5 = 0.0
    cases = sorted((ROOT / "sample_cases").glob("C*.md"), key=lambda p: int(p.stem[1:]))
    for p in cases:
        turns = parse_case(p)
        expected = next((u for _, u in reversed(turns) if u), [])
        msgs = []
        for user, urls in turns:
            msgs.append({"role": "user", "content": user})
            if urls:
                break
            msgs.append({"role": "assistant", "content": "(question)"})
        cands = {it.url for it in agent.candidates(msgs, [])}
        top5 = [it.url for it, _ in agent.index.search(agent.build_query(msgs), k=5)]
        exp = set(expected)
        missing = [u not in cat.by_url and u for u in exp]
        rc = len(exp & cands) / len(exp)
        r5 = len(exp & set(top5)) / len(exp)
        tot_cand += rc
        tot_bm5 += r5
        miss = [cat.by_url[u].name if u in cat.by_url else u for u in exp - cands]
        print(f"{p.stem:4} candidates={len(cands):2d} cand_recall={rc:.2f} bm25@5={r5:.2f} missed={miss}"
              + (f" NOT_IN_CATALOG={[m for m in missing if m]}" if any(missing) else ""))
    n = len(cases)
    print(f"\nmean candidate recall={tot_cand / n:.3f}   mean BM25 Recall@5={tot_bm5 / n:.3f}")


if __name__ == "__main__":
    main()
