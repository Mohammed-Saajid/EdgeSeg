import pytest
import random
import numpy as np
import torch
from edgeseg.checkpoint import (save_checkpoint, restore_checkpoint, rng_state,
                                checkpoint_upload_due, copy_checkpoint_atomic)

def test_checkpoint_roundtrip(tmp_path):
    model=torch.nn.Linear(2,2)
    opt=torch.optim.AdamW(model.parameters())
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3)
    scaler=torch.amp.GradScaler('cpu',enabled=True)
    scaler.scale(torch.ones(()))
    scaler.update(new_scale=128.)
    model(torch.ones(1,2)).sum().backward()
    opt.step(); sched.step()
    expected=model.weight.detach().clone()
    path=tmp_path/'latest.pt'
    save_checkpoint(path,model,opt,sched,scaler,0,.5,[rng_state()],{})
    with torch.no_grad():
        model.weight.zero_()
    for group in opt.param_groups:
        group['lr'] = .9
    sched.last_epoch = 99
    scaler.update(new_scale=8.)
    assert restore_checkpoint(path,model,opt,sched,scaler)==(1,.5)
    torch.testing.assert_close(model.weight,expected)
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['epoch'] == 0
    assert state['best'] == .5
    assert state['scheduler'] == sched.state_dict()
    assert state['scaler'] == scaler.state_dict()
    assert scaler.get_scale() == 128.
    assert state['optimizer']['param_groups'][0]['lr'] == opt.param_groups[0]['lr']
    for key, value in state['optimizer']['state'][0].items():
        actual=opt.state[next(iter(opt.state))][key]
        if torch.is_tensor(value):
            torch.testing.assert_close(actual, value)
        else:
            assert actual == value
    assert list(tmp_path.iterdir()) == [path]

@pytest.mark.parametrize('epoch, total, interval, expected', [
    (0, 10, 5, False), (3, 10, 5, False), (4, 10, 5, True),
    (9, 10, 5, True), (2, 3, 5, True), (4, 10, 1, True),
])
def test_checkpoint_upload_schedule(epoch, total, interval, expected):
    assert checkpoint_upload_due(epoch, total, interval) is expected

def test_checkpoint_upload_schedule_rejects_invalid_epoch():
    with pytest.raises(ValueError):
        checkpoint_upload_due(2, 2, 1)

def test_copy_checkpoint_is_atomic_and_preserves_file(tmp_path):
    source=tmp_path/'source.pt'
    source.write_bytes(b'previous-best')
    destination=tmp_path/'new-run'/'best.pt'
    copy_checkpoint_atomic(source,destination)
    assert destination.read_bytes() == source.read_bytes()
    assert list(destination.parent.iterdir()) == [destination]

def test_checkpoint_restores_selected_rank_rng(tmp_path):
    model=torch.nn.Linear(1,1)
    opt=torch.optim.SGD(model.parameters(),lr=.1)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    random.seed(7); np.random.seed(7); torch.manual_seed(7)
    rank0=rng_state()
    random.seed(19); np.random.seed(19); torch.manual_seed(19)
    rank1=rng_state()
    random.setstate(rank1['python']); np.random.set_state(rank1['numpy'])
    torch.set_rng_state(rank1['torch'])
    expected=(random.random(),np.random.random(),torch.rand(1))
    path=tmp_path/'latest.pt'
    save_checkpoint(path,model,opt,sched,scaler,4,.75,[rank0,rank1],{})
    random.seed(100); np.random.seed(100); torch.manual_seed(100)
    assert restore_checkpoint(path,model,opt,sched,scaler,rank=1)==(5,.75)
    actual=(random.random(),np.random.random(),torch.rand(1))
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2],expected[2])
