"""Deterministic, project-authored diagnostic suite, not a public quality benchmark."""
import json
from pathlib import Path

rows = []
def add(id, category, text, split='evaluation'):
    rows.append(dict(id=id, category=category, split=split, prompt=text))

add('calibration_copy', 'copy', 'Repeat this text exactly, without commentary:\n' + '\n'.join(f'Record {i}: the amber sensor reports a stable reading of {i+20} units.' for i in range(12)), 'calibration')
add('calibration_open', 'open', 'Explain why batching can improve GPU throughput but increase request latency.', 'calibration')
for j in range(2):
    passage = '\n'.join(f'Entry {i}: warehouse {"north" if j == 0 else "south"} stores {17+i*3} sealed containers, checked by technician {"Marta" if j == 0 else "Luca"}.' for i in range(10+j*3))
    add(f'copy_{j}', 'copy', 'Copy the following passage verbatim. Output only the passage, with no introduction.\n\n' + passage)
for j in range(2):
    code = '\n\n'.join(f'def compute_{i}(value):\n    result = value * {i+2}\n    return result + {i+j}' for i in range(9))
    add(f'edit_{j}', 'code_edit', 'Rewrite the Python code below, changing only the name "result" to "answer". Return the complete code.\n\n```python\n' + code + '\n```')
for j in range(2):
    facts = '\n'.join(f'Project {name}: owner {owner}; status active; region Europe; next review Friday; budget {100+j*50} units.' for name, owner in [('Atlas','Mira'),('Birch','Luca'),('Cedar','Nora'),('Delta','Emil'),('Elm','Sara'),('Fir','Hugo')])
    add(f'extract_{j}', 'extraction', 'Extract and reproduce exactly the full lines for projects Atlas, Cedar and Fir. No commentary.\n\n' + facts)
add('open_0', 'open', 'Explain the difference between latency and throughput in language model inference. Give a concrete example and discuss when optimizing one can hurt the other.')
add('open_1', 'open', 'Write an original short story about an astronomer who discovers that the stars are slowly changing color. Use vivid details.')
add('reason_0', 'reasoning', 'A store sells notebooks for 7 euros each. Sofia buys 6 notebooks and pays with 50 euros. Explain step by step how much change she receives.')
add('reason_1', 'reasoning', 'Explain why a cache can make a program slower. Discuss at least three mechanisms and how to measure them.')
Path('benchmarks/prompts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
