import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

TOKEN = re.compile(r"[A-Za-z0-9]+|[\u3400-\u9fff]")
DIMENSIONS = 384


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    abstract: str
    categories: str = ""

    @property
    def url(self) -> str | None:
        if re.fullmatch(r"(?:[a-z.-]+/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})(?:v[0-9]+)?", self.id):
            return f"https://arxiv.org/abs/{self.id}"
        return None


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def embedding(text: str) -> list[float]:
    features = tokens(text)
    features += [f"#{word[i:i+3]}" for word in features if len(word) > 4
                 for i in range(len(word) - 2)]
    vector = [0.0] * DIMENSIONS
    for feature, count in Counter(features).items():
        value = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest())
        vector[value % DIMENSIONS] += (1 if value >> 63 else -1) * (1 + math.log(count))
    norm = math.sqrt(sum(x * x for x in vector)) or 1
    return [x / norm for x in vector]


class Index:
    def __init__(self, papers: list[Paper]):
        self.papers = {paper.id: paper for paper in papers}
        self.counts = {p.id: Counter(tokens(p.title) * 2 + tokens(p.abstract)) for p in papers}
        self.lengths = {key: counts.total() for key, counts in self.counts.items()}
        self.average = sum(self.lengths.values()) / max(len(papers), 1) or 1
        self.df = Counter(word for counts in self.counts.values() for word in counts)
        self.vectors = {p.id: embedding(p.title + " " + p.abstract) for p in papers}

    def keyword(self, query: str, limit: int) -> list[str]:
        def score(key: str) -> float:
            counts = self.counts[key]
            length_norm = 1.2 * (.25 + .75 * self.lengths[key] / self.average)
            return sum(math.log1p((len(self.papers) - self.df[word] + .5) / (self.df[word] + .5))
                       * counts[word] * 2.2 / (counts[word] + length_norm)
                       for word in terms if counts[word])
        terms = set(tokens(query))
        scored = [(score(key), key) for key in self.papers]
        return [key for value, key in sorted(scored, key=lambda item: (-item[0], item[1]))[:limit] if value > 0]

    def vector(self, query: str, limit: int) -> list[str]:
        q = embedding(query)
        scored = [(sum(x * y for x, y in zip(q, v)), key) for key, v in self.vectors.items()]
        return [key for value, key in sorted(scored, key=lambda item: (-item[0], item[1]))[:limit] if value > .08]

    @staticmethod
    def fuse(*rankings: list[str], limit: int = 8) -> list[str]:
        score: Counter[str] = Counter()
        for ranking in rankings:
            for rank, key in enumerate(dict.fromkeys(ranking), 1):
                score[key] += 1 / (60 + rank)
        return sorted(score, key=lambda key: (-score[key], key))[:limit]
