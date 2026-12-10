"""Frozen, label-free guards over saved same-model draft and review outputs."""
from scoped_candidate_methods import key


def choose(method,plain,review,core,memory):
    p={key(v) for v in plain};r={key(v) for v in review};c={key(v) for v in core};m={key(v) for v in memory}
    if method=='agreement_guard':restore=bool(p) and p==c and p!=r
    elif method=='memory_guard':restore=bool(p) and p!=r and p<=m and (not r or not r<=m)
    else:raise ValueError(method)
    return (plain if restore else review),restore
