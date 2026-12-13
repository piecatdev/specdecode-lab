"""Request-local proposal selection for the tiled verifier."""

from bisect import bisect_left
from collections import defaultdict


class ReuseLookup:
    """Follow copied passages and recycle unused target predictions.

    Only emitted tokens enter the history. Guesses from rejected branches
    never enter the committed cache or output without a new verification.
    """

    def __init__(self, prompt):
        self.tokens = []
        self.ends = defaultdict(list)
        self.prompt_length = len(prompt)
        self.cursor = 0
        self.aligned = None
        self.aligned_width = 0
        self.pending_edit = None
        self.edits = {}
        self.source = None
        self.future = []
        self.successors = {}
        self.kind = "none"
        self.extend(prompt)

    def extend(self, tokens):
        for token in tokens:
            self.tokens.append(token)
            self.ends[token].append(len(self.tokens))

    def _match(self):
        tokens = self.tokens
        ends = self.ends[tokens[-1]]
        # Bound work even for very frequent separators in a long context.
        # Include the next prompt occurrence as well as recent occurrences.
        index = bisect_left(ends, self.cursor + 1)
        candidates = ends[-9:-1]
        if index < len(ends) - 1 and ends[index] < self.prompt_length:
            candidates.append(ends[index])
        best, source = 0, None
        for end in candidates:
            matched = 1
            while matched < min(8, end) and tokens[end-matched-1] == tokens[-matched-1]:
                matched += 1
            if matched >= best:
                best, source = matched, end
        return best, source

    def propose(self, limit):
        if self.aligned is not None:
            self.source = self.aligned
            self.kind = "aligned"
            width = self.aligned_width
        else:
            matched, self.source = self._match()
            self.kind = "suffix"
            width = 15 if matched >= 4 else 7 if matched >= 2 else 3
            # A unique one-token match often starts a copy. For a common
            # separator, prefer a more recent target guess if available.
            pending = self.tokens[-1]
            if matched <= 1 and len(self.ends[pending]) > 2 and pending in self.successors:
                self.source = None
                self.kind = "successor"
                return [self.successors[pending]][:limit]
            if self.source is None:
                # A short Jacobi step. Align stale predictions to the new
                # pending token and fill empty lanes with that token.
                self.kind = "lookahead"
                return (self.future + [pending] * 3)[:min(3, limit)]

        end = self.source + min(width, limit)
        if self.source < self.prompt_length:
            draft = self.tokens[self.source:min(end, self.prompt_length)]
            return [self.edits.get(t, t) for t in draft] if self.edits else draft
        return self.tokens[self.source:end]

    def observe(self, draft, accepted, emitted, predictions):
        """Update hints after rollback. Only the matching prefix is trusted."""
        self.future = predictions[accepted+1:accepted+4]
        # Prediction j+1 is the target's guess after draft token j, evaluated
        # on the old branch. A rejection makes it a hint, never a commitment.
        for j in range(accepted, len(draft)):
            self.successors[draft[j]] = predictions[j+1]

        # Confirm at least two following tokens before applying a substitution
        # elsewhere. The mismatch could instead be the end of a copied span.
        if self.pending_edit is not None and accepted >= 2:
            original, correction = self.pending_edit
            self.edits[original] = correction
        self.pending_edit = None
        self.aligned = None
        if self.source is not None and self.source < self.prompt_length and accepted >= 2:
            next_pos = self.source + accepted
            self.cursor = next_pos
            if next_pos + 1 < self.prompt_length:
                original = self.tokens[next_pos]
                correction = emitted[accepted]
                if original != correction:
                    self.pending_edit = original, correction
                    self.aligned_width = 3
                else:
                    self.edits.pop(original, None)
                    self.aligned_width = 26 if accepted >= 15 else 15
                self.aligned = next_pos + 1
        self.extend(emitted)
