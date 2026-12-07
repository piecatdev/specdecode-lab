import json
from pathlib import Path
from specdecode.telemetry import eligible


def test_host_gate_rejects_unknown_thermal_and_battery():
    s={'ac_power':True,'thermal_state':0,'low_power_mode':False,'load_average':[2,2,2],'logical_cpus':12}
    assert eligible(s)
    for field,value in [('thermal_state',None),('thermal_state',1),('ac_power',False),('low_power_mode',True),('load_average',[9,2,2])]:
        assert not eligible(dict(s,**{field:value}))


def test_suite_split_and_cap_contract():
    rows=[json.loads(s) for s in Path('benchmarks/v2/prompts.jsonl').read_text().splitlines()]
    dev={r['source_id'] for r in rows if r['split']=='development'}
    evaluation={r['source_id'] for r in rows if r['split']=='evaluation'}
    assert len(dev)==6 and len(evaluation)==12 and dev.isdisjoint(evaluation)
    assert len({r['prompt'] for r in rows})==18
    for r in rows:
        assert r['max_tokens']==(512 if r['category'].startswith('phase_') else 256)
