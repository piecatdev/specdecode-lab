from specdecode.reuse import ReuseLookup


def test_reuse_distinguishes_weak_and_strong_matches():
    prompt = list(range(30))
    for suffix, width in [([5], 3), ([4, 5], 7), ([2, 3, 4, 5], 15)]:
        lookup = ReuseLookup(prompt)
        lookup.extend(suffix)
        assert lookup.propose(15) == prompt[6:6+width]
        assert len(lookup.propose(2)) <= 2


def test_reuse_learns_an_edit_and_resets_after_rejection():
    lookup = ReuseLookup([1, 2, 3, 4, 5, 6, 4, 7, 8])
    lookup.extend([1])
    draft = lookup.propose(15)
    assert draft == [2, 3, 4]
    lookup.observe(draft, 2, [2, 3, 44], [2, 3, 44, 5])
    assert lookup.edits == {}
    assert lookup.propose(15) == [5, 6, 4]
    lookup.observe([5, 6, 4], 2, [5, 6, 44], [5, 6, 44, 7])
    assert lookup.edits == {4: 44}
    assert lookup.propose(15) == [7, 8]
    lookup.observe([7, 8], 0, [99], [99, 22, 23])
    assert lookup.propose(15) == [22, 23, 99]
    assert lookup.tokens[-4:] == [5, 6, 44, 99]


def test_reuse_stays_in_the_source_after_a_bonus():
    lookup = ReuseLookup([1, 2, 3, 4, 5, 6, 7, 4, 5, 8])
    lookup.extend([1])
    draft = lookup.propose(15)
    lookup.observe(draft, 3, [2, 3, 4, 5], [2, 3, 4, 5])
    assert lookup.propose(3) == [6, 7, 4]


def test_reuse_does_not_read_past_prompt_or_current_suffix():
    lookup = ReuseLookup([5, 6, 7])
    lookup.extend([6])
    assert lookup.propose(15) == [7]
    lookup.observe([7], 0, [8], [8, 77])
    assert lookup.propose(15) == [77, 8, 8]
    lookup.extend([8])
    assert lookup.propose(15) == [8]


def test_rejected_predictions_are_only_proposals_and_stay_request_local():
    prompt = [4, 70, 5, 70, 8]
    lookup = ReuseLookup(prompt)
    lookup.extend([4])
    draft = lookup.propose(15)
    assert draft == [70, 5, 70]
    lookup.observe(draft, 0, [70 + 1], [71, 23, 24, 25])
    assert lookup.tokens == prompt + [4, 71]
    assert lookup.propose(2) == [23, 24]
    lookup.extend([70])
    assert lookup.propose(15) == [25]
    assert lookup.kind == "successor"
    fresh = ReuseLookup(prompt)
    fresh.extend([70])
    assert fresh.propose(15) != [25]


def test_partial_acceptance_aligns_future_and_successors():
    lookup = ReuseLookup([1, 2, 3, 4])
    lookup.extend([1])
    draft = lookup.propose(3)
    lookup.observe(draft, 1, [2, 101], [2, 101, 102, 103])
    assert lookup.tokens == [1, 2, 3, 4, 1, 2, 101]
    assert lookup.successors == {3: 102, 4: 103}
    assert lookup.propose(3) == [102, 103, 101]
    assert lookup.propose(0) == []


def test_complete_copy_expands_and_respects_the_budget():
    lookup = ReuseLookup(list(range(100)))
    lookup.extend([0, 1, 2, 3])
    draft = lookup.propose(26)
    assert len(draft) == 15
    lookup.observe(draft, 15, draft + [19], draft + [19])
    assert lookup.propose(26) == list(range(20, 46))
    assert lookup.propose(6) == list(range(20, 26))


def test_unconfirmed_substitution_is_not_replayed():
    lookup = ReuseLookup([10, 11, 12, 13, 14, 15, 16, 13])
    lookup.extend([10])
    draft = lookup.propose(15)
    lookup.observe(draft, 2, [11, 12, 33], [11, 12, 33, 99])
    draft = lookup.propose(15)
    assert draft == [14, 15, 16]
    lookup.observe(draft, 0, [90], [90, 91, 92, 93])
    assert lookup.edits == {}
    assert lookup.aligned is None
