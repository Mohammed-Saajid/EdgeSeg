import torch
from edgeseg.checkpoint import save_checkpoint, restore_checkpoint, rng_state

def test_checkpoint_roundtrip(tmp_path):
    model=torch.nn.Linear(2,2)
    opt=torch.optim.AdamW(model.parameters())
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    expected=model.weight.detach().clone()
    path=tmp_path/'latest.pt'
    save_checkpoint(path,model,opt,sched,scaler,0,.5,[rng_state()],{})
    with torch.no_grad():
        model.weight.zero_()
    assert restore_checkpoint(path,model,opt,sched,scaler)==(1,.5)
    torch.testing.assert_close(model.weight,expected)
