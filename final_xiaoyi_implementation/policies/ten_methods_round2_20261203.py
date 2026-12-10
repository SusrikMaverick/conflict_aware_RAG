"""Round two: ten targeted interventions; no label-based generation decisions."""
import copy,datetime,re
from ten_methods_20261203 import ROOT,WS,read,digest,key,obj,enum,COMMON
PLAN=ROOT/'planning/ten_methods_round2_20261203';OUT=ROOT/'analysis/ten_methods_round2_20261203'
PREVIOUS=ROOT/'analysis/ten_methods_20261203'
METHODS=['date_collapse','cardinality_select','event_scope','frame_na','frame_relaxed','faithful_anchor','distinct_recovery','symmetric_review','blind_review','answer_challenge']
CONTROLS=['repeat_control']
DESIGNS={
'date_collapse':'Deterministic ablation: collapse only parseable date aliases and less-specific compatible dates in the saved CompleteSet answers. Different exact dates remain separate.',
'cardinality_select':'Infer whether the question permits one answer, multiple independent interpretations, or uncertain cardinality. Enforce at most one selected candidate only for an explicit single-answer decision.',
'event_scope':'Distinguish event identity and date granularity before answering; do not mix announcement, release, availability or other different events.',
'frame_na':'Add not_applicable for time/type and clarify absent restrictions; retain the original entity/relation fit gate with a new model audit.',
'frame_relaxed':'Deterministic matched ablation of the saved FrameCheck audit: keep accepted entity/relation fits unless time/type explicitly mismatch; uncertainty alone no longer vetoes.',
'faithful_anchor':'Retain the saved Faithful answer unless the model explicitly rejects it with a bound counter-span; additions need direct positive support and resolved conflict.',
'distinct_recovery':'Keep or correct the Faithful anchor and add only directly supported candidates answering a genuinely distinct referent/interpretation, excluding same-claim alternatives.',
'symmetric_review':'Use symmetric scrutiny for acceptance and rejection; examine whether an apparent counterclaim concerns the same relation and scope before selecting.',
'blind_review':'Hide draft origin/anchor mappings; retain the same unlabelled candidate pool and complete original documents to test anchoring by draft provenance.',
'answer_challenge':'Review the saved generic answer for unsupported extras, equivalent aliases and wrong event/referent, then check for missing independently valid answers.',
'repeat_control':'Matched extra-call control: generic review of the same saved generic answer with the same documents, candidates, budget and call count as AnswerChallenge.'}
MONTHS={n.lower():i for i,n in enumerate(['January','February','March','April','May','June','July','August','September','October','November','December'],1)}
MONTHS.update({n[:3]:v for n,v in list(MONTHS.items())});MONTHS['sept']=9

def date_key(value):
 s=value.strip().rstrip('.').lower();s=re.sub(r'(?<=\d)(st|nd|rd|th)\b','',s);s=s.replace(',','');s=' '.join(s.split())
 if re.fullmatch(r'\d{4}',s):return (int(s),None,None)
 m=re.fullmatch(r'(\d{4})-(\d{2})-(\d{2})',s)
 if m:
  y,mo,d=map(int,m.groups())
 else:
  m=re.fullmatch(r'([a-z]+)\s+(?:(\d{1,2})\s+)?(\d{4})',s)
  if not m or m[1] not in MONTHS:return None
  y,mo,d=int(m[3]),MONTHS[m[1]],int(m[2]) if m[2] else None
 try:datetime.date(y,mo,d or 1)
 except ValueError:return None
 return (y,mo,d)

def collapse_dates(answers):
 # No date is invented; choose original strings only. Do not equate different exact dates.
 unique=[];seen=set()
 for answer in answers:
  k=date_key(answer);identity=('date',k) if k else ('text',key(answer))
  if identity not in seen:unique.append((answer,k));seen.add(identity)
 result=[]
 for answer,k in unique:
  more_specific=k is not None and any(other is not None and other!=k and all(a is None or a==b for a,b in zip(k,other)) for _,other in unique)
  if not more_specific:result.append(answer)
 return result

def derived(row,method):
 if method=='date_collapse':return collapse_dates(row['previous_complete'])
 if method=='frame_relaxed':
  inventory={c['id']:c['answer'] for c in row['candidates']};audit=row['previous_frame']['audit']
  return [inventory[c] for c,e in audit.items() if e['decision']=='accept' and e['entity']=='fit' and e['relation']=='fit' and e['time']!='mismatch' and e['answer_type']!='mismatch']
 raise ValueError(method)

def payload(row,method,proposal=None):
 ids=[c['id'] for c in row['candidates']];spanids=['NONE',*[s['id'] for s in row['spans']]]
 fields=['question','documents','candidates'] if method=='blind_review' else ['question','documents','candidates','plain_anchor','faithful_anchor','agreed_core']
 content={f:row[f] for f in fields};instruction=COMMON
 schema=obj(dict(selected_ids=dict(type='array',items=enum(ids),maxItems=len(ids))))
 if method=='cardinality_select':
  schema=obj(dict(answer_mode=enum(['single','multiple','uncertain']),selected_ids=dict(type='array',items=enum(ids),maxItems=len(ids))))
  instruction+=('Determine whether the exact question has a single referent/event, genuinely multiple valid referents or interpretations, or uncertain cardinality. Contradictory values for ONE referent do not make it a multiple-answer question. For single mode place only the best justified answer first. For multiple mode preserve distinct valid answers and remove equivalent aliases. Do not use document count as a vote.')
 elif method=='event_scope':
  instruction+=('Resolve the requested event and its time precision. Distinguish announcements from releases, availability from introductions, and other different event stages. If a question asks for one event, inconsistent exact dates are alternatives, not complementary answers. Prefer a supported precise answer to also repeating its coarse year or month. Preserve independent valid interpretations when genuinely required.')
 elif method=='frame_na':
  entry=obj(dict(entity=enum(['fit','mismatch','uncertain']),relation=enum(['fit','mismatch','uncertain']),time=enum(['fit','mismatch','uncertain','not_applicable']),answer_type=enum(['fit','mismatch','uncertain','not_applicable']),decision=enum(['accept','reject','uncertain'])))
  schema=obj(dict(audit=obj({cid:copy.deepcopy(entry) for cid in ids})))
  instruction+=('Audit every candidate for identity, requested relation/direction, time and answer type. A time or type restriction not imposed by the question or relation is not_applicable, not uncertain. Explicit temporal/version constraints must still fit. Do not invent unstated constraints. Mark accept only when the candidate answers the exact question and conflicts are resolved.')
 elif method in ['faithful_anchor','distinct_recovery']:
  content['spans']=row['spans']
  entry=dict(fit=enum(['direct','mismatch','uncertain']),decision=enum(['accept','reject','uncertain']),conflict=enum(['none','resolved','unresolved']),support_span=enum(spanids),counter_span=enum(spanids))
  if method=='distinct_recovery':entry['distinct_from_anchor']=dict(type='boolean')
  schema=obj(dict(audit=obj({cid:obj(copy.deepcopy(entry)) for cid in ids})))
  instruction+=('Audit every candidate, using the Faithful draft as a fallible starting point. A bound span is a source location, not proof of truth. Cite a span that positively asserts the exact requested relation as support. Reject a draft only when a counter-span directly contradicts or demonstrates a relation/entity mismatch in that draft. Mark unresolved same-scope conflict explicitly. ')
  if method=='distinct_recovery':instruction+='For additions, distinct_from_anchor must mean a genuinely different valid referent or interpretation of this exact question, not an alias, a competing date, a different event or a mutually exclusive value for the same claim. '
 elif method=='symmetric_review':
  instruction+=('Apply the same evidential standard to selecting a candidate and removing it. A counterpassage must concern the same entity, relation, event and time. Do not reject valid answers merely because unrelated text differs; do not accept mutually exclusive values as a way to avoid deciding. Preserve all supported independent answers and remove unsupported extras and redundant aliases.')
 elif method=='blind_review':
  instruction+=('No candidate origin or draft has authority. Select solely from the unlabelled inventory using the exact question, original documents and a carefully limited fallible prior. Choose one supplied spelling per equivalent answer.')
 elif method in ['answer_challenge','repeat_control']:
  content['review_draft_ids']=row['previous_generic_ids']
  instruction+=('Challenge each selected draft answer: is it actually asserted for the right relation/event, merely mentioned, a redundant alias, or an incompatible alternative? Remove unsupported extras. Check for missing independently valid answers without adding same-claim alternatives. Return the best complete set.' if method=='answer_challenge' else 'Review the fallible draft and all candidate alternatives. Return the best complete answer set.')
 else:raise ValueError(method)
 return dict(messages=[dict(role='user',content=instruction+'\nInput: '+__import__('json').dumps(content,ensure_ascii=False))],max_tokens=1536,schema=schema,penalty=1.05)

def select(row,method,value):
 inventory={c['id']:c['answer'] for c in row['candidates']};spans={s['id'] for s in row['spans']}
 if method=='frame_na':
  audit=value['audit'];assert set(audit)==set(inventory)
  ids=[c for c,e in audit.items() if e['decision']=='accept' and e['entity']=='fit' and e['relation']=='fit' and all(e[k] in ['fit','not_applicable'] for k in ['time','answer_type'])]
 elif method in ['faithful_anchor','distinct_recovery']:
  audit=value['audit'];assert set(audit)==set(inventory)
  ids=[c for c in row['faithful_anchor'] if not (audit[c]['fit']!='uncertain' and audit[c]['decision']=='reject' and audit[c]['counter_span'] in spans)]
  for c in inventory:
   e=audit[c];good=e['fit']=='direct' and e['decision']=='accept' and e['conflict']!='unresolved' and e['support_span'] in spans
   if c not in row['faithful_anchor'] and c not in ids and good and (method!='distinct_recovery' or e['distinct_from_anchor']):ids.append(c)
 else:
  ids=list(dict.fromkeys(value['selected_ids']))
  if method=='cardinality_select' and value['answer_mode']=='single':ids=ids[:1]
 if any(c not in inventory for c in ids):raise ValueError('Unknown candidate')
 return list(dict.fromkeys(inventory[c] for c in ids))
