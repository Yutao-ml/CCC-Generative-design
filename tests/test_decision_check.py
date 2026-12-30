from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decision_check import triple_accuracy, influence
from verified_decisions import ranked


def test_agreement_matches_direct_enumeration():
    actual = [1, 9, 2, 6, 3, 2, 5]
    predicted = [2, 3, 4, 5, 2, 1, 4]
    def winner(group,y):
        return max(group,key=lambda i:(y[i],i))
    trials = [winner(g,actual) == winner(g,predicted) for g in combinations(range(7),3)]
    assert triple_accuracy(actual,predicted) == np.mean(trials)
    assert triple_accuracy(actual,actual) == 1
    assert triple_accuracy(np.arange(7), -np.arange(7)) == 0


def test_deletion_range_matches_exhaustive():
    y=np.array([1.,5.,2.,7.,12.])
    pred=np.array([2.,4.,1.,7.,9.])
    values=[]
    for i in range(5):
        t,p=np.delete(y,i),np.delete(pred,i)
        values.append(1-((p-t)**2).sum()/((t-t.mean())**2).sum())
    stats=influence(y,pred)
    assert np.isclose(stats['r2_J_loo_min'],min(values))
    assert np.isclose(stats['r2_J_loo_max'],max(values))


def test_queue_cannot_change_verified_order_or_skip_a_case():
    names=['u','v']
    forecast=[dict(id=k,FE_J=j,FE_I=.05*(i+1),upper_penalty=i) for i,(k,j) in enumerate(zip(names,[100.,50.]))]
    history=[[k,t,21+i,20,1+i,5,j] for i,(k,j) in enumerate(zip(names,[100.,50.])) for t in range(0,51,10)]
    before=ranked(names,history,forecast)
    forecast[0]['upper_penalty']=3.
    after=ranked(names,history,forecast)
    assert before[0]['queue'] != after[0]['queue']
    assert before[0]['FE_rank'] == after[0]['FE_rank'] == 2
    with pytest.raises(ValueError):
        ranked(names,history[:-1],forecast)
    with pytest.raises(ValueError):
        ranked(names,history,forecast[::-1])
    with pytest.raises(ValueError):
        ranked(names*2,history,forecast)
