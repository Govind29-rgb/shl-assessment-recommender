# Approach: Conversational SHL Assessment Recommender

## Design in one paragraph

A FastAPI service with one LLM call per turn. On each `POST /chat` the service (1) recovers the current shortlist from the conversation history, (2) retrieves candidate assessments with BM25 keyword search, (3) asks the LLM for a JSON decision that names items **by catalog ID only**, and (4) validates that decision in code before building the response. If the LLM fails or is slow, a deterministic fallback still returns a valid answer.

```
history ──► recover shortlist ──► BM25 + name match ──► LLM (JSON: intent, reply, ids, end)
                                                              │
                         response ◄── validate in code ◄──────┘
                    (ids → catalog items, 0–10 items, rules per intent)
```

## Key decisions

**The whole catalog fits in the prompt as an index.** The catalog has 377 items. Each is listed as one line (`[ID] name | type codes | duration`, about 5.5k tokens), so the model can choose any item, including ones keyword search misses (e.g. Rust → *Linux Programming*). Full details (description, levels, languages, duration) are added only for about 30 retrieved items, which grounds comparisons without sending 430 KB per call.

**IDs, not names or URLs, from the LLM.** The model returns integer IDs; code maps them to catalog entries and drops unknown IDs. Names, URLs and `test_type` codes are always copied from the catalog, so the recommendations cannot contain a hallucinated test or link.

**Stateless, with state in the reply.** The API stores nothing. Whenever the agent gives a shortlist, the reply ends with a `Shortlist:` block of exact catalog names. On the next request the service parses the latest such block to recover the shortlist, and gives it to the model as `CURRENT SHORTLIST`. That makes refinement ("drop REST, add Docker") edit the existing list instead of starting over. The block is stripped from history before it is shown to the model.

**Rules enforced in code, not just in the prompt.**
- `clarify` and `refuse` always return `recommendations: []` and `end_of_conversation: false`.
- At most 10 items, de-duplicated.
- From the 3rd user message the agent may not ask more questions: the prompt says so, and if the model still asks, code commits to a shortlist (previous list or retrieval). The PDF counts 8 turns across both sides, so the agent may get only 4 replies.
- `compare` and `confirm` with no IDs keep the current shortlist, so a final "thanks" turn never loses the list that gets scored.

**Retrieval: BM25 plus exact name matching, no embeddings (yet).** Recruiter queries are dominated by technology and skill names (Java, SQL, Docker, Excel, OPQ), where keyword search is precise. Name matching guarantees that an item whose distinctive name words all appear in the query ("Docker" → *Docker (New)*) is shown in detail. A small synonym table maps recruiter wording to catalog wording (cognitive → ability/verify, SJT → situational judgment). It starts instantly with no network, which keeps `/health` safe under the 120 s startup rule.

**Prompt.** Static rules first (scope, the five intents, how to build a battery, output schema), then the catalog index, then the per-turn context. The battery guidance comes from reading the sample traces: role-specific K tests first, a cognitive test for professional/graduate/senior roles, OPQ32r as the default personality measure, SJT for graduates, and "say so and offer the closest" when the catalog has no exact test.

**Latency and cost.** One call per turn, `temperature=0`, a 22 s client timeout and no retries, to stay inside the 30 s limit. On failure the fallback answers from BM25 (a question for vague first messages, a top-5 shortlist otherwise).

## Evaluation and what changed because of it

- **Tests** (`pytest`, 17 tests, LLM stubbed): schema on every path, malformed input → 422, hallucinated IDs dropped, 10-item cap, empty list on clarify/refuse, stateless shortlist recovery, turn-limit rule, retry on unusable output, LLM-failure fallback.
- **Contract**: `scripts/validate_submission.sh` → READY.
- **Retrieval** (`scripts/eval_retrieval.py`, offline): share of expected items that reach the LLM's detailed candidates, 0.81 → 0.83 after adding exact name matching.
- **End to end** (`scripts/eval_conversations.py`): replays the 10 sample conversations against the running service and scores Recall@5 on the final shortlist.

| Iteration | Mean Recall@5 | Change |
|---|---|---|
| 1 | 0.47 | First version. About half the LLM answers were empty or cut off (`max_tokens=900`), so the keyword fallback answered instead. |
| 2 | 0.65 | Output budget 3000 tokens, one retry when the output is not valid JSON, logging of `finish_reason`. No more fallbacks. |
| 3 | 0.74 | Prompt rules from error analysis: OPQ32r as the default personality measure within the top 5, prefer current product versions (Verify Interactive, full simulations), treat new constraints as refinement, no padding, Smart Interview Live Coding for unsupported languages. |

The slowest call was about 15 s, under the 30 s limit. The remaining misses are mostly judgement calls (e.g. which contact-centre solution) and vary a little between runs. I stopped tuning at this point to avoid overfitting to the 10 public traces; the prompt rules are catalog conventions, not case-specific answers.

**What didn't work:** the small output budget (empty or truncated JSON); letting the model choose freely without defaults, which often left OPQ32r out or pushed it below position 5.

## What I would do next

- Add `text-embedding-3-small` vectors in embedded Chroma (committed index) and fuse them with BM25, if the conversation eval shows semantic misses that the catalog index doesn't recover.
- An LLM-simulated user for evaluation, closer to the real harness than fixed replays.

## AI tools used

I used Claude (Anthropic) as an AI coding assistant: it helped design the architecture, write the code, tests and evaluation scripts, and analyse the evaluation runs. I ran the service and the evaluations against the provided LiteLLM endpoint, reviewed the results and decided which changes to keep. The service itself uses `claude-haiku-5.5` through the provided endpoint.
