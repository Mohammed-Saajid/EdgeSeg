import argparse
import json
import torch
from torch.utils.data import DataLoader
from edgeseg.config import load_config
from edgeseg.dataset import CamVidDataset
from edgeseg.model import build_model
from edgeseg.losses import build_loss
from edgeseg.evaluator import evaluate

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True); p.add_argument('--checkpoint',required=True)
    args=p.parse_args(); cfg=load_config(args.config)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test=CamVidDataset(cfg.data_root,'test',cfg.height,cfg.width,cfg.ignore_class,
                       mask_color_tolerance=cfg.mask_color_tolerance)
    train=CamVidDataset(cfg.data_root,'train',cfg.height,cfg.width,cfg.ignore_class,
                        mask_color_tolerance=cfg.mask_color_tolerance)
    cfg.encoder_weights=None
    model=build_model(cfg,len(test.names)).to(device)
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False)['model'])
    metrics,matrix=evaluate(model,DataLoader(test,batch_size=cfg.batch_size),build_loss(cfg,train,device),device,len(test.names))
    print(json.dumps({'classes':test.names,'metrics':metrics,'confusion':matrix.tolist()},indent=2))

if __name__=='__main__':
    main()
