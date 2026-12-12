"""Walk through a conversation and print what happens inside the agent at each step.

    python scripts/demo_trace.py            # uses the real LLM if OPENAI_API_KEY is set
    python scripts/demo_trace.py --fake     # a stand-in "AI" so it runs with no key
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.llm as llm_mod  # noqa: E402
from app.agent import Agent  # noqa: E402
from app.catalog import Catalog  # noqa: E402

FAKE = "--fake" in sys.argv or not os.environ.get("OPENAI_API_KEY")
CONVERSATION = [
    "I need an assessment",
    "Mid-level Java developer, about 4 years, works a lot with stakeholders",
    "Also add a SQL test",
    "Thanks, that's perfect",
]

cat = Catalog.load()
agent = Agent(cat)
line = "─" * 78


def fake_llm(system: str, messages: list[dict], timeout: float = 22.0) -> dict:
    """A stand-in for the real AI: crude keyword rules, only so the flow can be shown."""
    last = messages[-1]["content"].lower()
    current = system.split("CURRENT SHORTLIST:")[1]
    ids = [int(x.split("]")[0]) for x in current.split("[")[1:]]
    if "thanks" in last or "perfect" in last:
        return {"intent": "confirm", "reply": "Great, your shortlist is final.", "shortlist_ids": ids,
                "end_of_conversation": True}
    if "add" in last and ids:
        extra = agent.index.name_matches(last)
        return {"intent": "refine", "reply": "Added it; the rest is unchanged.",
                "shortlist_ids": ids + [it.id for it in extra[:1]], "end_of_conversation": False}
    if len(messages) == 1 and len(last.split()) < 6:
        return {"intent": "clarify", "reply": "Happy to help. What role are you hiring for, and at what level?",
                "shortlist_ids": [], "end_of_conversation": False}
    picks = [cat.find_by_name(n) for n in ["Core Java (Advanced Level) (New)", "Java 8 (New)",
                                          "Occupational Personality Questionnaire OPQ32r", "SHL Verify Interactive G+"]]
    return {"intent": "recommend", "reply": "Here are tests for a mid-level Java developer who works with stakeholders.",
            "shortlist_ids": [p.id for p in picks if p] + [99999], "end_of_conversation": False}


real_llm = llm_mod.chat_json


def traced_llm(system: str, messages: list[dict], timeout: float = 22.0) -> dict:
    print(f"\n[STEP 4] Prompt sent to the {'STAND-IN ' if FAKE else ''}AI")
    print(f"  total prompt size: {len(system):,} characters (~{len(system) // 4:,} tokens)")
    print("  first lines of the catalog listing:")
    listing = system.split("CATALOG LISTING")[1].splitlines()[3:6]
    for l in listing:
        print(f"    {l}")
    print("    ... (all 377 tests)")
    print("  CURRENT SHORTLIST section:")
    for l in system.split("CURRENT SHORTLIST:")[1].strip().splitlines():
        print(f"    {l}")
    print(f"  chat history passed to the AI: {len(messages)} message(s)")
    out = (fake_llm if FAKE else real_llm)(system, messages, timeout)
    print(f"\n[STEP 5] {'Stand-in AI' if FAKE else 'AI'} answered (raw JSON):")
    print("  " + json.dumps(out))
    return out


llm_mod.chat_json = traced_llm

print(f"Mode: {'STAND-IN AI (no API key)' if FAKE else 'REAL AI via ' + os.environ.get('OPENAI_BASE_URL', '')}")
messages: list[dict] = []  # this list plays the CLIENT's memory (SHL's program keeps it)
for n, text in enumerate(CONVERSATION, 1):
    print(f"\n{line}\nREQUEST {n}\n{line}")
    messages.append({"role": "user", "content": text})
    print(f"[STEP 1] Client appends the user message and sends the WHOLE array ({len(messages)} messages):")
    for m in messages:
        short = m["content"].replace("\n", " / ")
        print(f"    {m['role']:9}: {short[:110]}")

    shortlist = agent.current_shortlist(messages)
    print("\n[STEP 2] Server looks for the latest 'Shortlist:' note in old bot replies:")
    print("    found: " + (", ".join(it.name for it in shortlist) if shortlist else "nothing (no list yet)"))

    cands = agent.candidates(messages, shortlist)
    print(f"\n[STEP 3] Search finds {len(cands)} candidate tests to describe in detail. First 6:")
    for it in cands[:6]:
        print(f"    [{it.id}] {it.name} ({it.test_type})")

    result = agent.respond(messages)

    print("\n[STEP 6] Code checks the answer and builds the response (unknown IDs dropped):")
    print(json.dumps({**result, "reply": result["reply"]}, indent=2, ensure_ascii=False)
          .replace("\n", "\n    ").join(["    ", ""]))

    messages.append({"role": "assistant", "content": result["reply"]})
    print("\n[STEP 7] Server forgets everything. Client appends the bot's reply TEXT to its array.")
    if result["end_of_conversation"]:
        print("\nend_of_conversation is true, so the client stops here.")
        break
