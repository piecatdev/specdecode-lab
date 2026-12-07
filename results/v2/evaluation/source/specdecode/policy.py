"""Pure Python lookup and a wall-time-aware speculation controller."""
from dataclasses import dataclass, field


class Lookup:
    """Incremental n-gram index. Most recent usable match, longest n-gram first."""
    def __init__(self, tokens, min_n=2, max_n=4):
        self.tokens = []
        self.index = {}
        self.min_n, self.max_n = min_n, max_n
        self.extend(tokens)

    def extend(self, tokens):
        for token in tokens:
            self.tokens.append(int(token))
            end = len(self.tokens)
            for n in range(self.min_n, min(end, self.max_n) + 1):
                key = tuple(self.tokens[end-n:end])
                self.index.setdefault(key, []).append(end)

    def propose(self, limit):
        for n in range(min(len(self.tokens), self.max_n), self.min_n - 1, -1):
            key = tuple(self.tokens[-n:])
            for end in reversed(self.index.get(key, [])):
                # Exclude the current suffix; do not propose unseen tokens.
                if end < len(self.tokens):
                    return self.tokens[end:min(end + limit, len(self.tokens))]
        return []


def accepted_prefix(draft, predictions):
    """Return only the contiguous matching prefix, never later matches."""
    for i, token in enumerate(draft):
        if token != predictions[i]:
            return i
    return len(draft)


@dataclass
class CostController:
    """Estimate committed tokens / second, with margin and bounded reprobes.

    Survival[i] estimates P(first i+1 proposals all accepted). Costs are observed
    wall times by actual draft length; absent lengths are deliberately explored.
    State resets per request. No benchmark answers or labels enter the policy.
    """
    arms: tuple = (2, 4, 8)
    margin: float = 0.05
    cooldown: int = 8
    alpha: float = 0.25
    base: float | None = None
    costs: dict = field(default_factory=dict)
    survival: list = field(default_factory=lambda: [0.8 ** (i+1) for i in range(8)])
    samples: int = 0
    wait: int = 0

    def choose(self):
        if self.samples < 4:
            return 0
        if self.wait:
            self.wait -= 1
            return 0
        for k in self.arms:
            if k not in self.costs:
                return k
        scores = {k: (1 + sum(self.survival[:k])) / self.costs[k] for k in self.arms}
        best = max(scores, key=scores.get)
        if scores[best] > (1 + self.margin) / self.base:
            return best
        # One small probe followed by cooldown: recovery is possible after a
        # phase change, but this is not a worst-case no-regression guarantee.
        self.wait = self.cooldown
        return self.arms[0]

    def observe(self, k, accepted, seconds):
        seconds = max(seconds, 1e-9)
        if k == 0:
            self.base = seconds if self.base is None else (1-self.alpha)*self.base + self.alpha*seconds
            self.samples += 1
            return
        self.costs[k] = seconds if k not in self.costs else (1-self.alpha)*self.costs[k] + self.alpha*seconds
        # A first mismatch determines all later prefix-survival events as zero.
        for i in range(k):
            self.survival[i] = (1-self.alpha)*self.survival[i] + self.alpha*(i < accepted)


@dataclass
class AcceptanceController:
    """Simple baseline: grow on full acceptance, shrink on rejection; no timing."""
    length: int = 2
    maximum: int = 8

    def choose(self):
        return self.length

    def observe(self,k,accepted,seconds):
        if not k:return  # no lookup match is not evidence about acceptance
        if accepted==k:self.length=min(self.maximum,self.length+2)
        elif accepted==0:self.length=max(1,self.length//2)
        else:self.length=max(1,self.length-1)
