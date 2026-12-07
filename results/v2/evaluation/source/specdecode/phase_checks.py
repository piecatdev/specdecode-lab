"""Post-generation lexical phase checks; never inputs to decoding policy.

Accept bracketed labels inline or bare labels alone on a line. Exact-copy
instruction compliance is separate from the operational high/low-reuse test.
"""
import re


def sections(text):
    pattern=r'(?m)^[ \t]*(?:\[(COPY|ORIGINAL)\]|(COPY|ORIGINAL)(?=[ \t]*:?[ \t]*$))[ \t]*:?[ \t]*'
    found=[]
    for match in re.finditer(pattern,text):
        name=match.group(1) or match.group(2)
        if name not in [x[0] for x in found]:found.append((name,match.start(),match.end()))
    return [(name,end,found[i+1][1] if i+1<len(found) else len(text)) for i,(name,start,end) in enumerate(found)]


def check_phases(text,prompt,category):
    passage=prompt.split('\n\nPassage:\n',1)[1]
    parts=sections(text);by_name={name:text[start:end] for name,start,end in parts}
    expected=['COPY','ORIGINAL'] if category=='phase_copy_first' else ['ORIGINAL','COPY']
    ordered=[name for name,_,_ in parts]==expected
    def words(s):return re.findall(r'\b\w+\b',s.lower())
    p=words(passage);grams={tuple(p[i:i+5]) for i in range(len(p)-4)}
    def overlap(s):
        w=words(s)
        return len(w),sum(tuple(w[i:i+5]) in grams for i in range(max(0,len(w)-4)))/max(1,len(w)-4)
    original=by_name.get('ORIGINAL','');copied=by_name.get('COPY','')
    n_original,original_overlap=overlap(original);n_copy,copy_overlap=overlap(copied)
    novel=n_original>=40 and original_overlap<=0.2
    reuse=n_copy>=40 and copy_overlap>=0.5
    exact=passage in copied
    return {'ordered_markers':ordered,'exact_copy':exact,'original_words':n_original,
            'copy_words':n_copy,'copy_source_5gram_overlap':copy_overlap,'copy_high_overlap':reuse,
            'original_source_5gram_overlap':original_overlap,'original_low_overlap':novel,
            'strict_instruction_pass':ordered and exact and novel,
            'phase_contract_pass':ordered and reuse and novel}
