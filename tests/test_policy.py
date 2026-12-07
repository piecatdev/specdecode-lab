from specdecode.policy import Lookup, CostController, accepted_prefix


def test_lookup_only_returns_observed_continuation():
    l = Lookup([1, 2, 3, 4, 1, 2])
    assert l.propose(2) == [3, 4]
    l.extend([9, 1, 2])
    assert l.propose(1) == [9]
    assert Lookup([1,2,3]).propose(8) == []


def test_accept_only_contiguous_prefix():
    assert accepted_prefix([1,2,3],[1,8,3,7]) == 1
    assert accepted_prefix([1,2],[1,2,7]) == 2
    assert accepted_prefix([1],[8,7]) == 0
    assert accepted_prefix([],[4]) == 0


def test_controller_uses_cost_not_acceptance_alone():
    c = CostController()
    for _ in range(4):
        assert c.choose() == 0
        c.observe(0,0,0.01)
    for k in c.arms:
        c.observe(k,k,1.0)  # perfect acceptance, still much too expensive
    assert c.choose() == 2  # bounded recovery probe
    assert [c.choose() for _ in range(8)] == [0]*8
    for k in c.arms:
        c.costs[k] = .012
    assert c.choose() == 8


def test_acceptance_baseline_reacts_to_acceptance_not_cost():
    from specdecode.policy import AcceptanceController
    c=AcceptanceController()
    c.observe(2,2,1000)
    assert c.choose()==4
    c.observe(4,0,.001)
    assert c.choose()==2
    c.observe(0,0,2)
    assert c.choose()==2
    c.observe(2,1,1)
    assert c.choose()==1


def test_cost_controller_recovers_after_cooldown():
    c=CostController()
    for _ in range(4):c.observe(0,0,.01)
    for k in c.arms:c.observe(k,0,.1)
    assert c.choose()==2
    for _ in range(c.cooldown):assert c.choose()==0
    assert c.choose()==2  # bounded re-probe, not permanently disabled
    for _ in range(30):
        c.observe(2,2,.005)
        c.observe(4,4,.006)
        c.observe(8,8,.007)
    for _ in range(c.cooldown):c.choose()
    assert c.choose()==8
