"""Maximum one-to-one exact-alias answer-set metrics."""
from evaluation import normalize

def matching(predicted,groups):
    """Maximum bipartite matching; no prediction can count for two gold groups."""
    owner={}
    def augment(i,seen):
        for j,g in enumerate(groups):
            if predicted[i] not in g or j in seen:continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen):owner[j]=i;return True
        return False
    return sum(augment(i,set()) for i in range(len(predicted)))

def exact_pr(answers,status,groups):
    predicted=sorted({normalize(x) for x in answers}-{''})
    gold=[{normalize(x) for x in g}-{''} for g in groups]
    tp=matching(predicted,gold) if status not in ['error','parse_error'] else 0
    n=len(predicted);g=len(gold);p=tp/n if n else None;r=tp/g
    return dict(tp=tp,fp=n-tp,fn=g-tp,predicted_count=n,gold_count=g,precision=p,recall=r,
        f1=2*tp/(n+g),gold_group_recall_exact=sum(bool(set(predicted)&a) for a in gold)/g if status not in ['error','parse_error'] else 0)
