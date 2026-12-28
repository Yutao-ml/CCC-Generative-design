from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from queue_review import cut, verified_loss, priority
from dmegan_examples.registered import overlap, area_tensor, encode


def test_resampling_preserves_units_and_gradients():
    a = overlap()
    np.testing.assert_allclose(a.sum(axis=1), 1)
    np.testing.assert_allclose(a.sum(axis=0), 100/512)
    x = np.random.default_rng(123).integers(0,256,size=(1,1,512,512),dtype=np.uint8)
    v = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    t = area_tensor(v)
    np.testing.assert_array_equal(t.detach().numpy().round(), encode(x))
    t.mean().backward()
    np.testing.assert_allclose(v.grad.numpy(),1/512**2)


def test_queue_and_deferred_decision():
    assert cut(np.arange(7.),np.ones(7,bool)) is None
    assert cut(np.arange(19.),np.ones(19,bool)) == 1
    with pytest.raises(ValueError):
        verified_loss([[10.,np.nan]])
    with pytest.raises(ValueError):
        verified_loss([[0.,1.]])
    assert verified_loss([[100.,1.],[200.,1.]])[0] < verified_loss([[100.,1.],[200.,1.]])[1]
    ids = priority(np.array([[10.,2.],[20.,1.]]),np.zeros((2,2)),{'upper_decile':{'cut_A_cm2':None}})
    assert ids.tolist()==[1,0]
