from scripts.report_v2 import ratio_and_ci


def test_paired_bootstrap_preserves_constant_speed_ratio():
    rows=[]
    for i in range(3):
        for rep in range(5):
            base=(i+1)*(rep+1)
            for mode,seconds in [('stock',base),('adaptive',base/2)]:
                rows.append(dict(id=str(i),repeat=rep,mode=mode,seconds=seconds,token_parity=True))
    result=ratio_and_ci(rows,'adaptive',draws=100)
    assert result['ratio']==result['low']==result['high']==2
    assert result['paired_runs']==15
    rows[-1]['token_parity']=False
    assert not ratio_and_ci(rows,'adaptive',draws=100)['parity']


def test_empty_sensitivity_does_not_invent_an_estimate():
    assert ratio_and_ci([],'adaptive') is None
