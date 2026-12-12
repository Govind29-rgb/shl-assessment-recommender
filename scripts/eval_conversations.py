"""Replay the sample conversations against a running server and score them.

Replays each case's user messages in order (stopping early if the agent ends the
conversation), then reports Recall@5 of the final recommendations against the
case's final expected shortlist, plus simple behaviour checks.

    uvicorn app.main:app --port 8000 &        # with a real .env loaded
    python scripts/eval_conversations.py --url http://localhost:8000

Note: the real evaluator uses an LLM-simulated user that answers our questions;
a fixed replay is a cheaper approximation for iterating on prompts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.eval_retrieval import parse_case  # noqa: E402


def post(url: str, messages: list[dict]) -> tuple[dict, float]:
    req = urllib.request.Request(url + "/chat", data=json.dumps({"messages": messages}).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=35) as r:
        return json.loads(r.read()), time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--cases", nargs="*", help="e.g. C1 C4")
    args = ap.parse_args()

    paths = sorted((ROOT / "sample_cases").glob("C*.md"), key=lambda p: int(p.stem[1:]))
    if args.cases:
        paths = [p for p in paths if p.stem in args.cases]
    recalls = []
    for p in paths:
        turns = parse_case(p)
        expected = set(next((u for _, u in reversed(turns) if u), []))
        msgs, body, slow = [], {}, 0.0
        print(f"\n=== {p.stem}")
        for user, _ in turns:
            msgs.append({"role": "user", "content": user})
            body, dt = post(args.url, msgs)
            slow = max(slow, dt)
            names = [r["name"] for r in body["recommendations"]]
            print(f"  U: {user[:90]}")
            print(f"  A ({dt:.1f}s): {body['reply'].split('Shortlist:')[0].strip()[:160]}")
            if names:
                print(f"     recs: {names}")
            msgs.append({"role": "assistant", "content": body["reply"]})
            if body["end_of_conversation"]:
                break
        top5 = {r["url"] for r in body.get("recommendations", [])[:5]}
        rec = len(expected & top5) / len(expected) if expected else 0.0
        recalls.append(rec)
        print(f"  Recall@5={rec:.2f}  slowest call={slow:.1f}s")
    if recalls:
        print(f"\nMean Recall@5 over {len(recalls)} cases: {sum(recalls) / len(recalls):.3f}")


if __name__ == "__main__":
    main()
