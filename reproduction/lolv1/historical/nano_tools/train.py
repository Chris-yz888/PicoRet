"""Single-device complete training loop using the same BasicSR Nano model/losses.

Supports Adam, upstream schedules, AMP, EMA+BN buffers, distillation, repair
supervision, internal validation, atomic checkpoints and deterministic resume.
No LMDB, W&B, TensorBoard or pretrained VGG is required for MSE-only smoke tests.
The official HybridLoss recipe still requires its actual dependencies/weights.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from basicsr.data.paired_image_nano_dataset import Dataset_PairedImageNano
from basicsr.models.nano_image_restoration_model import NanoImageCleanModel
from .common import (load_config, seed_all, choose_device, metrics, average_rows,
                     atomic_torch_save, write_json)


class EpochBatchSampler:
    def __init__(self,n,batch,seed,epoch,start_batch=0):
        self.n,self.batch,self.seed,self.epoch,self.start=n,batch,seed,epoch,start_batch
    def __len__(self): return max(0,self.n//self.batch-self.start)
    def __iter__(self):
        g=torch.Generator().manual_seed(self.seed+self.epoch)
        ids=torch.randperm(self.n,generator=g).tolist()
        for b in range(self.start,self.n//self.batch):
            yield [(self.epoch,i) for i in ids[b*self.batch:(b+1)*self.batch]]


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'])
    if s['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(s['cuda'])


@torch.no_grad()
def validate(model,dataset,device):
    net=model.net_g_ema if hasattr(model,'net_g_ema') else model.net_g
    was=net.training;net.eval();rows=[]
    for i in range(len(dataset)):
        batch=dataset[i];lq=batch['lq'][None].to(device);gt=batch['gt'][None].to(device)
        out=net(lq)
        rows.append(metrics(out,gt,lq))
    if was and not model.freeze_trunk: net.train()
    return average_rows(rows)


def run_training(config,out,device='auto',stop_after=None,resume=None,no_val=False,workers=None):
    cfg=deepcopy(config);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    device=choose_device(device)
    cfg.update(is_train=True,dist=False,num_gpu=1 if device.type=='cuda' else 0)
    if device.type=='cuda':
        torch.cuda.set_device(0 if device.index is None else device.index)
    if cfg.get('use_amp') and device.type!='cuda':
        raise ValueError('Standalone AMP is enabled only on CUDA; use use_amp:false for CPU')
    seed=int(cfg.get('manual_seed',100));seed_all(seed)
    if cfg.get('deterministic',False):
        torch.use_deterministic_algorithms(True)
        if torch.backends.cudnn.is_available(): torch.backends.cudnn.benchmark=False
    tr_opt=deepcopy(cfg['datasets']['train']);tr_opt.update(phase='train',seed=seed)
    train=Dataset_PairedImageNano(tr_opt)
    val=None
    if not no_val and 'val' in cfg['datasets']:
        vopt=deepcopy(cfg['datasets']['val']);vopt['phase']='val';val=Dataset_PairedImageNano(vopt)
        trainpaths={str(p['gt'].resolve()) for p in train.paths}
        if any(str(p['gt'].resolve()) in trainpaths for p in val.paths):
            raise ValueError('Training/validation target-path overlap. Use disjoint training-scene manifests.')
    batch=int(tr_opt.get('batch_size_per_gpu',8));nworkers=int(tr_opt.get('num_worker_per_gpu',0) if workers is None else workers)
    if len(train)<batch: raise ValueError('Training set smaller than batch size; reduce batch_size_per_gpu')
    model=NanoImageCleanModel(cfg)
    start=0;epoch=0;next_batch=0;best=-float('inf')
    if resume:
        # Training states include Python/NumPy RNG. Load only trusted local states.
        state=torch.load(resume,map_location='cpu',weights_only=False)
        for field in ('network_g','train','datasets'):
            if state['config'][field]!=cfg[field]:
                raise ValueError(f'Resume config differs in {field}; use pretrain weights for a new experiment')
        model.get_bare_model(model.net_g).load_state_dict(state['params'],strict=True)
        if hasattr(model,'net_g_ema'): model.net_g_ema.load_state_dict(state['params_ema'],strict=True)
        model.optimizer_g.load_state_dict(state['optimizer'])
        for scheduler,saved in zip(model.schedulers,state['schedulers']): scheduler.load_state_dict(saved)
        model.amp_scaler.load_state_dict(state['scaler'])
        start=state['iter'];epoch=state['epoch'];next_batch=state['next_batch'];best=state['best_psnr']
        restore_rng(state['rng'])
    total=int(cfg['train']['total_iter']);limit=min(total,int(stop_after)) if stop_after is not None else total
    if limit<=start: raise ValueError('stop_after/total_iter must exceed the resume iteration')
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
    write_json(out/'environment.json',dict(torch=str(torch.__version__),device=str(device),cuda=torch.version.cuda,
              train_pairs=len(train),val_pairs=len(val) if val else 0,seed=seed,
              note='Checkpoint params are real. Smoke runs are not LOL benchmark evidence.'))
    logpath=out/'train.jsonl';current=start
    def save(tag):
        payload={'params':{k:v.detach().cpu() for k,v in model.get_bare_model(model.net_g).state_dict().items()},
                 'network_g':deepcopy(cfg['network_g']),'iter':current}
        if hasattr(model,'net_g_ema'):
            payload['params_ema']={k:v.detach().cpu() for k,v in model.net_g_ema.state_dict().items()}
        atomic_torch_save(payload,out/f'{tag}.pth')
        training={**payload,'optimizer':model.optimizer_g.state_dict(),'schedulers':[s.state_dict() for s in model.schedulers],
                  'scaler':model.amp_scaler.state_dict(),'rng':rng_state(),'epoch':epoch,'next_batch':next_batch,
                  'best_psnr':best,'config':deepcopy(cfg)}
        atomic_torch_save(training,out/f'{tag}.state.pth')
    while current<limit:
        sampler=EpochBatchSampler(len(train),batch,seed,epoch,next_batch)
        loader=DataLoader(train,batch_sampler=sampler,num_workers=nworkers,
                          generator=torch.Generator().manual_seed(seed+epoch+345),pin_memory=device.type=='cuda')
        for data in loader:
            current+=1;next_batch+=1;t0=time.perf_counter()
            model.update_learning_rate(current,warmup_iter=cfg['train'].get('warmup_iter',-1))
            model.feed_train_data(data);model.optimize_parameters(current)
            if device.type=='cuda': torch.cuda.synchronize()
            row={'iter':current,'epoch':epoch,'lr':model.optimizer_g.param_groups[0]['lr'],
                 'seconds':time.perf_counter()-t0,**model.get_current_log()}
            vf=int(cfg.get('val',{}).get('val_freq',1000))
            if val is not None and current%vf==0:
                vals=validate(model,val,device);row['validation']=vals
                if vals['psnr']>best:
                    best=vals['psnr'];save('best')
            with open(logpath,'a',encoding='utf-8') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
            pf=int(cfg.get('logger',{}).get('print_freq',100))
            if current==1 or current%pf==0 or current==limit:
                print(f"iter={current} loss={row['l_total']:.6g} repair={row['repair_abs_mean']:.4g}",flush=True)
            sf=int(cfg.get('logger',{}).get('save_checkpoint_freq',10000))
            if current%sf==0 or current==limit:
                save(f'iter_{current:06d}')
                save('last')
            if current>=limit: break
        if current<limit: epoch+=1;next_batch=0
    return out/'last.pth'


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--opt',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--device',default='auto');ap.add_argument('--steps',type=int);ap.add_argument('--resume')
    ap.add_argument('--no-val',action='store_true');ap.add_argument('--workers',type=int);ap.add_argument('--threads',type=int,default=4)
    a=ap.parse_args();torch.set_num_threads(a.threads)
    run_training(load_config(a.opt),a.out,a.device,a.steps,a.resume,a.no_val,a.workers)
