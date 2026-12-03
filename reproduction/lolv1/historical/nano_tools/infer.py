"""Full-resolution inference, intermediate export and paired metrics.

All outputs use actual checkpoint predictions. No oracle exposure adjustment.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from basicsr.data.paired_image_nano_dataset import image_index, read_rgb
from .common import checkpoint_network, choose_device, to_numpy, save_png, metrics, write_csv, write_json, average_rows


def infer(checkpoint,lq_dir,out,gt_dir=None,opt=None,device='auto',key='params_ema',save_aux=False):
    device=choose_device(device);net,netopt,actual_key=checkpoint_network(checkpoint,device,opt,key)
    inputs=image_index(lq_dir);targets=image_index(gt_dir) if gt_dir else None
    out=Path(out);rows=[]
    for stem,path in inputs.items():
        x=read_rgb(path)[None].to(device)
        with torch.no_grad():
            if hasattr(net,'repair_location'):
                aux=net(x,return_aux=True);pred=aux['output']
            else:
                pred=net(x);aux={'output':pred}
        save_png(out/'enhanced'/f'{stem}.png',pred)
        row={'id':stem}
        if targets is not None:
            if stem not in targets: raise FileNotFoundError(f'Missing GT for {stem}')
            gt=read_rgb(targets[stem])[None].to(device)
            if gt.shape!=pred.shape: raise ValueError(f'Shape mismatch: {stem}')
            row.update(metrics(pred,gt,x))
        if save_aux:
            for name in ('repaired_input','prior_input','skip_input','repair_gate','repair_delta','product_delta','direct_delta'):
                if name not in aux: continue
                arr=to_numpy(aux[name]);dest=out/'aux'/name/f'{stem}.npy';dest.parent.mkdir(parents=True,exist_ok=True)
                np.save(dest,arr.astype(np.float32))
                # Signed residuals remain in .npy; no misleading clipped visualization.
                if name in {'repaired_input','prior_input','skip_input','repair_gate'}:
                    save_png(out/'aux'/name/f'{stem}.png',arr,16)
        rows.append(row)
    write_csv(out/'per_image.csv',rows)
    write_json(out/'summary.json',{'images':len(rows),'mean':average_rows(rows),'parameter_key':actual_key,
              'network_g':netopt,'metrics':'Clipped float RGB; SSIM reuses Enhancement/utils.py (11x11 Gaussian, sigma 1.5, RGB mean); no GT-mean correction. PSNR floor MSE=1e-12. Image-level metric means.',
              'note':'Full-frame inference. No tile approximation or test-time augmentation.'})
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--lq',required=True)
    ap.add_argument('--gt');ap.add_argument('--out',required=True);ap.add_argument('--opt');ap.add_argument('--device',default='auto')
    ap.add_argument('--key',default='params_ema');ap.add_argument('--save-aux',action='store_true');ap.add_argument('--threads',type=int,default=4)
    a=ap.parse_args();torch.set_num_threads(a.threads);infer(a.checkpoint,a.lq,a.out,a.gt,a.opt,a.device,a.key,a.save_aux)
