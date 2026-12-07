"""Score arithmetic and structural validation; no model calls."""
import re

def obj(props):return {'type':'object','properties':props,'required':list(props),'additionalProperties':False}

def array(item):return {'type':'array','items':item}

def validate_result(row,selected,parsed):
    text=row['answer'];valid_ids={f['id'] for f in row['facts']}
    coverage=parsed['coverage'];ids=[v['fact_id'] for v in coverage]
    if len(ids)!=len(set(ids)) or set(ids)!=set(selected):raise ValueError('Coverage IDs do not exactly match selected facts')
    def quote(q,required):
        if required and (not q.strip() or q not in text):raise ValueError('Evidence quote absent from answer')
        if not required and q!='':raise ValueError('Unexpected quote on unsupported field')
    for entry in coverage:quote(entry['answer_quote'],entry['status']=='covered')
    spans=[];supported=contradicted=0
    for claim in parsed['claims']:
        q=claim['answer_quote'];quote(q,True);span=(text.index(q),text.index(q)+len(q))
        if any(span[0]<b and a<span[1] for a,b in spans):raise ValueError('Overlapping claim evidence')
        spans.append(span);refs=claim['reference_ids']
        if len(refs)!=len(set(refs)) or not set(refs)<=valid_ids:raise ValueError('Invalid claim reference IDs')
        judged=claim['status'] in ('supported','contradicted')
        if bool(refs)!=judged:raise ValueError('Missing or unexpected claim evidence IDs')
        supported+=claim['status']=='supported';contradicted+=claim['status']=='contradicted'
    quote(parsed['relevance_quote'],parsed['addresses_question'])
    covered=sum(c['status']=='covered' for c in coverage)
    return dict(status='evaluated',IC_evidence=covered/len(selected) if selected else None,
       FA_evidence=1/(1+contradicted) if supported+contradicted else None,
       RC_evidence=float(parsed['addresses_question']),TA_evidence=None,
       denominator=len(selected),n_covered=covered,n_supported=supported,n_contradicted=contradicted,
       n_unverifiable=sum(c['status']=='unverifiable' for c in parsed['claims']),
       n_nonfactual=sum(c['status']=='nonfactual' for c in parsed['claims']),claim_unit='literal_sentence')

def answer_units(text):
    # Literal evidence addresses, not generated claims or semantic slots.
    pieces=[t.strip() for t in re.split(r'(?<=[.!?])\s+|\n+',text) if t.strip()]
    unique=list(dict.fromkeys(pieces))
    assert all(t in text for t in unique)
    return unique
