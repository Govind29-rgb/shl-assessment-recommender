"""Load the SHL catalog and expose it in the shapes the agent needs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "shl_product_catalog.json"

# CONTRACT.md: test_type letter for each catalog `keys` value.
KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}


@dataclass(frozen=True)
class Item:
    id: int
    name: str
    url: str
    description: str
    keys: tuple[str, ...]
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    duration: str
    remote: str
    adaptive: str
    test_type: str = field(default="")

    def compact_line(self) -> str:
        """One short line per item: every item fits in the prompt this way."""
        dur = f" | {self.duration}" if self.duration else ""
        return f"[{self.id}] {self.name} | {self.test_type}{dur}"

    def detail_block(self, max_desc: int = 450) -> str:
        desc = self.description.strip()
        if len(desc) > max_desc:
            desc = desc[:max_desc].rsplit(" ", 1)[0] + "..."
        levels = ", ".join(self.job_levels) or "n/a"
        langs = ", ".join(self.languages[:6]) + (" ..." if len(self.languages) > 6 else "")
        return (
            f"[{self.id}] {self.name}\n"
            f"  type: {self.test_type} ({', '.join(self.keys)}); duration: {self.duration or 'n/a'}; "
            f"remote: {self.remote}; adaptive: {self.adaptive}\n"
            f"  job levels: {levels}\n"
            f"  languages: {langs or 'n/a'}\n"
            f"  description: {desc}"
        )

    def to_recommendation(self) -> dict:
        return {"name": self.name, "url": self.url, "test_type": self.test_type}


def _test_type(keys: list[str]) -> str:
    codes = []
    for k in keys:
        code = KEY_TO_CODE.get(k.strip())
        if code and code not in codes:
            codes.append(code)
    return ", ".join(codes)


def _clean_duration(raw: str) -> str:
    raw = (raw or "").strip()
    m = re.search(r"(\d+)", raw)
    if m:
        return f"{m.group(1)} min"
    return raw


class Catalog:
    def __init__(self, items: list[Item]):
        self.items = items
        self.by_id = {it.id: it for it in items}
        self.by_url = {it.url: it for it in items}
        self._by_norm_name = {self.normalize(it.name): it for it in items}
        # Longest names first, so "Verify - G+" doesn't shadow a longer name containing it.
        self._names_longest_first = sorted(items, key=lambda it: len(it.name), reverse=True)

    @staticmethod
    def normalize(s: str) -> str:
        return re.sub(r"[^a-z0-9+#]+", " ", s.lower()).strip()

    @classmethod
    def load(cls, path: Path = CATALOG_PATH) -> "Catalog":
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = []
        for i, r in enumerate(raw):
            if not r.get("link") or not r.get("name"):
                continue
            keys = r.get("keys") or []
            items.append(
                Item(
                    id=i,
                    name=r["name"].strip(),
                    url=r["link"].strip(),
                    description=(r.get("description") or "").strip(),
                    keys=tuple(keys),
                    job_levels=tuple(r.get("job_levels") or []),
                    languages=tuple(r.get("languages") or []),
                    duration=_clean_duration(r.get("duration") or r.get("duration_raw") or ""),
                    remote=r.get("remote") or "",
                    adaptive=r.get("adaptive") or "",
                    test_type=_test_type(keys),
                )
            )
        return cls(items)

    def find_by_name(self, name: str) -> Item | None:
        return self._by_norm_name.get(self.normalize(name))

    def names_in_text(self, text: str) -> list[Item]:
        """Catalog items whose exact name appears in `text`, in order of appearance."""
        found: list[tuple[int, Item]] = []
        taken: list[tuple[int, int]] = []
        for it in self._names_longest_first:
            start = 0
            while True:
                pos = text.find(it.name, start)
                if pos < 0:
                    break
                end = pos + len(it.name)
                if not any(pos < e and end > s for s, e in taken):
                    taken.append((pos, end))
                    found.append((pos, it))
                    break
                start = pos + 1
        found.sort(key=lambda x: x[0])
        out, seen = [], set()
        for _, it in found:
            if it.id not in seen:
                seen.add(it.id)
                out.append(it)
        return out

    def compact_listing(self) -> str:
        return "\n".join(it.compact_line() for it in self.items)
