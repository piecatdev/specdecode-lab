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


def test_phase_check_rejects_copying_in_both_sections():
    from specdecode.phase_checks import check_phases
    passage=' '.join('source'+str(i) for i in range(60))
    prompt='Tasks\n\nPassage:\n'+passage
    copied='[ORIGINAL]\n'+passage+'\n[COPY]\n'+passage
    check=check_phases(copied,prompt,'phase_open_first')
    assert check['ordered_markers'] and check['exact_copy']
    assert not check['original_low_overlap'] and not check['phase_contract_pass']
    novel=' '.join('novel'+str(i) for i in range(50))
    check=check_phases('[ORIGINAL]\n'+novel+'\n[COPY]\n'+passage,prompt,'phase_open_first')
    assert check['phase_contract_pass']
