"""BM25 keyword search over the catalog.

The catalog has only 377 items, so a small in-memory BM25 index is fast, needs no
external service at startup, and handles exact technology names (Java, SQL, Docker)
well, which is where most of the recall comes from.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .catalog import Catalog, Item

STOPWORDS = set(
    """a an the and or of for to in on at by with from as is are be was were it its this that these those
    we our us you your they their i me my he she his her them who whom which what when where why how
    need needs want wants looking hire hiring hired role roles position job jobs candidate candidates
    assessment assessments test tests testing solution solutions recommend recommendation please can could
    would should will do does did have has had any some all also just like about around into over more
    new good best right one two three use using used etc""".split()
)

# Small, hand-picked expansions for words that recruiters use but the catalog does not.
SYNONYMS = {
    "developer": ["programming", "software", "engineer"],
    "engineer": ["programming", "software", "engineering"],
    "programmer": ["programming", "software"],
    "coder": ["programming", "coding"],
    "personality": ["personality", "behavior", "opq"],
    "behavioural": ["behavior", "personality"],
    "behavioral": ["behavior", "personality"],
    "cognitive": ["ability", "aptitude", "reasoning", "verify"],
    "aptitude": ["ability", "reasoning", "verify"],
    "reasoning": ["verify", "ability"],
    "numerical": ["numerical", "verify", "calculation"],
    "verbal": ["verbal", "verify", "comprehension"],
    "sjt": ["situational", "judgment", "scenarios"],
    "situational": ["situational", "judgment", "scenarios"],
    "judgement": ["judgment"],
    "graduate": ["graduate", "entry"],
    "graduates": ["graduate", "entry"],
    "leadership": ["leadership", "manager", "executive", "director"],
    "executive": ["executive", "leadership", "director"],
    "cxo": ["executive", "leadership", "director"],
    "sales": ["sales", "selling"],
    "salesperson": ["sales"],
    "call": ["contact", "center", "phone"],
    "callcentre": ["contact", "center"],
    "centre": ["center"],
    "customer": ["customer", "service"],
    "excel": ["excel", "microsoft"],
    "word": ["word", "microsoft"],
    "safety": ["safety", "dependability"],
    "english": ["english", "language", "spoken"],
    "spoken": ["svar", "spoken"],
    "frontend": ["javascript", "html", "css", "angular", "react"],
    "backend": ["programming", "sql", "api"],
    "devops": ["docker", "kubernetes", "linux", "aws"],
    "cloud": ["aws", "azure", "cloud"],
    "admin": ["administrative", "clerical", "office"],
    "administrative": ["clerical", "office"],
    "accountant": ["accounting", "finance"],
    "finance": ["financial", "accounting"],
    "financial": ["financial", "accounting", "finance"],
    "analyst": ["analysis", "analytical", "data"],
    "data": ["data", "analysis", "statistics"],
    "motivation": ["motivation", "mq"],
    "integrity": ["dependability", "safety"],
}

# Words in item names that say nothing about the content ("Docker (New)" -> {"docker"}).
NAME_FILLER = {"level", "general", "essentials", "advanced", "entry", "basic", "fundamentals",
               "2.0", "8.0", "365", "ms", "microsoft", "shl", "interactive", "report", "solution"}

_TOKEN_RE =re.compile(r"[a-z0-9][a-z0-9+#.]*")


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN_RE.findall(text.lower()):
        t = t.rstrip(".")
        if not t or t in STOPWORDS:
            continue
        toks.append(t)
        # "node.js" -> also "node", "js"; "c#.net" -> parts
        if "." in t:
            toks.extend(p for p in t.split(".") if p and p not in STOPWORDS)
    return toks


def expand(tokens: list[str]) -> list[str]:
    out = list(tokens)
    for t in tokens:
        out.extend(SYNONYMS.get(t, []))
    return out


class BM25Index:
    def __init__(self, catalog: Catalog, k1: float = 1.4, b: float = 0.6):
        self.catalog = catalog
        self.k1, self.b = k1, b
        self.docs: list[Counter] = []
        for it in catalog.items:
            # Name is repeated so a match in the title outweighs one in the description.
            text = " ".join(
                [it.name] * 3
                + list(it.keys)
                + list(it.job_levels)
                + [it.description]
            )
            self.docs.append(Counter(tokenize(text)))
        self.doc_len = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.doc_len) / max(len(self.docs), 1)
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._name_cores = [set(tokenize(it.name)) - NAME_FILLER for it in catalog.items]

    def name_matches(self, query: str) -> list[Item]:
        """Items whose distinctive name words all appear in the query ("Docker" -> "Docker (New)")."""
        q = set(tokenize(query))
        out = []
        for it, core in zip(self.catalog.items, self._name_cores):
            if core and core <= q:
                out.append(it)
        # Most specific (longest) names first.
        out.sort(key=lambda it: -len(self._name_cores[it.id]))
        return out

    def search(self, query: str, k: int = 30) -> list[tuple[Item, float]]:
        q = Counter(expand(tokenize(query)))
        if not q:
            return []
        scores = []
        for idx, d in enumerate(self.docs):
            s = 0.0
            dl = self.doc_len[idx]
            for term, qtf in q.items():
                tf = d.get(term)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                s += qtf * idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                scores.append((idx, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        items = self.catalog.items
        return [(items[i], s) for i, s in scores[:k]]
