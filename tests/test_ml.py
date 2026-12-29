from app.ml import train,predict
import pytest

def test_models():
    d,*_,metrics=train()
    assert len(metrics)==3
    assert all(0<=m['accuracy']<=1 for m in metrics.values())
    assert all(0<=v<=1 for v in predict(d.data.iloc[0].tolist()).values())

def test_invalid():
    with pytest.raises(ValueError): predict([1])
