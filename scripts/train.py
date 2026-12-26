import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import uuid
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from edgeseg.config import load_config
from edgeseg.dataset import CamVidDataset
from edgeseg.model import build_model
from edgeseg.losses import build_loss
from edgeseg.trainer import train_one_epoch
from edgeseg.evaluator import evaluate
from edgeseg.distributed import setup, unwrap
from edgeseg.checkpoint import rng_state, save_checkpoint, restore_checkpoint
from edgeseg.instrumentation.reproducibility import seed_all, manifest
from edgeseg.instrumentation.logger import setup_logger
from edgeseg.instrumentation.tracker import Tracker
from edgeseg.instrumentation.system_monitor import SystemMonitor
from edgeseg.instrumentation.profiler import make_profiler
from contextlib import nullcontext

def main():
    # parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    
    # load config
    cfg = load_config(args.config)
    
    # distributed training setup
    rank, world, device = setup()
    
    tracker = None
    try:
        seed_all(cfg.seed+rank, cfg.deterministic) # using different seeds for different processes
        run_id = [datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8] if rank==0 else None] # run id
        
        # broadcasting the run id to all the processes from process 0
        if world>1:
            dist.broadcast_object_list(run_id, src=0)
        out = cfg.output_dir/run_id[0] # configuring output dir
        out.mkdir(parents=True, exist_ok=True) # creating out dir
        
        log = setup_logger(out/f'rank{rank}.log') # setting up logger
        
        params = cfg.model_dump(mode='json') # loading the config as a dict
        
        if rank==0: # for the base process alone
            (out/'config.json').write_text(json.dumps(params,indent=2)) # write config in out dir
            (out/'manifest.json').write_text(json.dumps(manifest(cfg.data_root, cfg.dataset_fingerprinting),indent=2)) # write manifest in out
            
            # Initialize MLFlow Tracker
            tracker = Tracker(cfg.experiment, {**params,'world_size':world,'global_batch':cfg.batch_size*world,'profile_run':args.profile or cfg.profile,'resume':str(args.resume)})
            # Load config and Manifest to MLFlow
            tracker.artifact(out/'config.json'); tracker.artifact(out/'manifest.json')
            
        # Initialize Train and Val datasets
        def dataset(split, augment=False):
            return CamVidDataset(cfg.data_root,split,cfg.height,cfg.width,cfg.ignore_class,augment)
        train = dataset('train',cfg.augment)
        val = dataset('val') if rank==0 else None
        
        # Intialize Sampler
        sampler = DistributedSampler(train,num_replicas=world,rank=rank,seed=cfg.seed,drop_last=True)
        # Initialize Loader
        loader = DataLoader(train,batch_size=cfg.batch_size,sampler=sampler,drop_last=True,num_workers=cfg.workers,pin_memory=device.type=='cuda')
        
        if not len(loader):
            raise ValueError('No complete training batches')
        
        # Initialize Val data loader
        val_loader = DataLoader(val,batch_size=cfg.batch_size,num_workers=cfg.workers) if rank==0 else None
        
        model = build_model(cfg,len(train.names)).to(device) # build model and move to device
        if world>1:
            model = torch.nn.parallel.DistributedDataParallel(model,device_ids=[device.index] if device.type=='cuda' else None) # Wrapping model with distr wrapper
        
        criterion = build_loss(cfg,train,device)  # build loss function
        optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate) # initialize optimizer
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg.epochs) # Initialize LR scheduler
        
        amp = cfg.amp and device.type=='cuda' 
        scaler = torch.amp.GradScaler('cuda',enabled=amp) # For automatic Mixed Precision
        
        start,best = 0,-1. # initializing Start and best scores
        
        if args.resume: # if it is a resume run
            start,best = restore_checkpoint(args.resume,model,optimizer,scheduler,scaler,rank)
        
        with SystemMonitor(out/'system.jsonl') if rank==0 else nullcontext(): # Executing on the first or the only GPU
            for epoch in range(start,cfg.epochs): # iterating through the epochs
                sampler.set_epoch(epoch)
                with make_profiler((cfg.profile or args.profile) and epoch==start,out/f'profile_rank{rank}',device) as prof:
                    metrics = train_one_epoch(model,loader,criterion,optimizer,scaler,device,len(train.names),amp,prof)
                lr = optimizer.param_groups[0]['lr']
                scheduler.step()
                if rank==0:
                    validation, matrix = evaluate(unwrap(model),val_loader,criterion,device,len(train.names))
                    values = {'lr':lr}
                    for prefix, result in [('train',metrics),('val',validation)]:
                        values.update({f'{prefix}/{k}':v for k,v in result.items() if k!='per_class_iou'})
                        values.update({f'{prefix}/iou/{name}':v for name,v in zip(train.names,result['per_class_iou'])})
                    tracker.metrics(values,epoch)
                    (out/f'confusion_{epoch:03}.json').write_text(json.dumps(matrix.tolist()))
                    tracker.artifact(out/f'confusion_{epoch:03}.json')
                    log.info('Epoch %d: %s',epoch+1,values)
                states = [None]*world
                if world>1:
                    dist.all_gather_object(states,rng_state())
                else:
                    states[0]=rng_state()
                if rank==0:
                    improved = validation['miou']>best
                    if improved:
                        best=validation['miou']
                    save_checkpoint(out/'latest.pt',model,optimizer,scheduler,scaler,epoch,best,states,params)
                    tracker.artifact(out/'latest.pt')
                    if improved:
                        save_checkpoint(out/'best.pt',model,optimizer,scheduler,scaler,epoch,best,states,params)
                        tracker.artifact(out/'best.pt')
                if world>1:
                    dist.barrier()
        if tracker:
            tracker.artifact(out/'system.jsonl'); tracker.artifact(out/'rank0.log')
            for trace in out.glob('profile_rank*/*'):
                tracker.artifact(trace)
            tracker.close()
    except BaseException:
        if tracker:
            tracker.close('FAILED')
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

if __name__=='__main__':
    main()
