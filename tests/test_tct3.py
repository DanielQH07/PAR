import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tct3"))
import runner as r
from budget import metric


def test_cli_matrix(monkeypatch):
    import train
    parse = argparse.ArgumentParser.parse_args
    class Parsed(Exception):
        pass
    def capture(self, *args, **kwargs):
        raise Parsed(parse(self,*args,**kwargs))
    monkeypatch.setattr(argparse.ArgumentParser,"parse_args",capture)
    outputs = set()
    for stage in ["P1_raw","P2_warm","BCE"]:
        for job in r.jobs(stage, r.SEEDS):
            _, seed, fold, enc, head = job
            monkeypatch.setattr(sys,"argv",r.command(job)[2:])
            with pytest.raises(Parsed) as exc:
                train.main()
            conf=exc.value.args[0]
            assert conf.seed==seed and conf.held_out_domain==fold
            assert conf.ema==0 and conf.unfreeze==0 and conf.lp_epochs==0
            assert conf.reinit_head==(stage!="P2_warm")
            assert (conf.tct_tau_json is not None)==(head=="C12all")
            assert (conf.neg_pstar_cap==.38)==(head=="C7")
            assert (conf.label_smoothing==0)==(head=="C0")
            assert f"BB_{enc}_s{seed}/{fold}/" in conf.init_from
            outputs.add(conf.output_dir)
    assert len(outputs)==72


def test_resume(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"OUT",tmp_path)
    job=next(r.jobs("P1_raw",[605]))
    d=tmp_path/r.name(job)
    d.mkdir()
    for f in ["metrics.json","probe.npz","probe_val.npz","best_ema.pth"]:
        (d/f).write_text("test")
    assert not r.complete(job)
    (d/"DONE").write_text(r.name(job))
    assert r.complete(job)
    r.run(job)
    (d/"probe.npz").write_bytes(b"")
    assert not r.complete(job)
    (tmp_path/"STOP").touch()
    with pytest.raises(SystemExit, match="STOP"):
        r.run(job)


def test_budget():
    x=np.ones(100)
    labels=np.arange(100)<10
    values,curve=metric(x,labels)
    assert values["k2"]==pytest.approx(2)
    assert values["k20"]==pytest.approx(20)
    assert np.all(np.diff(curve)>=0)
    assert values["early"]==pytest.approx(.9/np.log(10))
