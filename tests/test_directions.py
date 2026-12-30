from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from direction_summary import report, sign_test, read
from gradient_probe import compare, DATA


def test_source_selection_and_contrasts():
    r = report()['FE_penalty']
    assert r['original']['minus_vs_plus']['lower'] == 11
    assert r['refit']['minus_vs_plus']['lower'] == 17
    assert r['refit_minus_original_downhill']['lower'] == 14
    assert sign_test(np.zeros(20)) == 1.
    assert np.isclose(sign_test(np.array([-1.,1.,-1.,-1.,-1.,-1.])), 14/64)


@pytest.mark.parametrize('prefix',['','refit_'])
def test_incomplete_or_swapped_histories_rejected(prefix):
    rows=read('directions/'+prefix+'paired.csv')
    for r in rows:
        r['sign']=int(r['sign'])
    history=DATA/(prefix+'history.csv')
    assert len(compare(rows,history)) == len(rows)
    with pytest.raises(ValueError):
        compare(rows[::-1],history)
    with pytest.raises(ValueError):
        compare(rows[:-1],history)
