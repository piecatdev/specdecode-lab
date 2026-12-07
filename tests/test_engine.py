"""Exact integer-logit oracle: exercises cache rollback independent of BF16 noise."""
import mlx.core as mx
import mlx.nn as nn
import pytest
from specdecode.engine import run
from specdecode.policy import Lookup


class Cache:
    def __init__(self):
        self.tokens = mx.array([],dtype=mx.int32)
    @property
    def state(self):
        return [self.tokens]
    def is_trimmable(self):
        return True
    def trim(self,n):
        self.tokens=self.tokens[:-n]
        return n


class Oracle(nn.Module):
    def make_cache(self):
        return [Cache()]
    def __call__(self,x,cache):
        prefix=mx.sum(cache[0].tokens)
        targets=(mx.cumsum(x[0])+prefix)%11
        cache[0].tokens=mx.concatenate([cache[0].tokens,x[0]])
        return (mx.arange(11)[None,None,:]==targets[None,:,None]).astype(mx.float32)*10


@pytest.mark.parametrize('bad_at',[None,0,1,3])
@pytest.mark.parametrize('budget',[1,2,7,23])
def test_verifier_against_exact_oracle(monkeypatch,bad_at,budget):
    def proposals(self,limit):
        s=sum(self.tokens)
        result=[]
        for _ in range(limit):
            token=s%11
            result.append(token)
            s+=token
        if bad_at is not None and bad_at<len(result):
            result[bad_at]=(result[bad_at]+1)%11
        return result
    monkeypatch.setattr(Lookup,'propose',proposals)
    model=Oracle()
    expected=run(model,[1,2,3],set(),budget,'stock')['tokens']
    for mode in ('plain','fixed2','fixed4','fixed8','adaptive','conservative','heuristic'):
        actual=run(model,[1,2,3],set(),budget,mode)['tokens']
        assert actual==expected


def test_eos_inside_accepted_block(monkeypatch):
    def proposals(self,limit):
        s=sum(self.tokens)
        out=[]
        for _ in range(limit):
            out.append(s%11); s+=out[-1]
        return out
    monkeypatch.setattr(Lookup,'propose',proposals)
    for mode in ('stock','plain','fixed8','adaptive','conservative','heuristic'):
        assert run(Oracle(),[1,2,3],{2},30,mode)['tokens']==[6,1,2]


def test_timer_waits_for_generation_stream(monkeypatch):
    from mlx_lm.generate import generation_stream
    real_sync = mx.synchronize
    calls = []
    def sync(stream=None):
        calls.append(stream)
        return real_sync(stream)
    monkeypatch.setattr(mx, 'synchronize', sync)
    run(Oracle(), [1,2,3], set(), 7, 'stock')
    assert sum(stream is generation_stream for stream in calls) == 2
