from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.model import PINN
from src.reference import generate_reference
from src.trainer import load_checkpoint

def main():
    # Rebuild architecture, restore weights, and recompute whole-grid metrics.
    p=argparse.ArgumentParser(); p.add_argument("--config",required=True); p.add_argument("--checkpoint",required=True); args=p.parse_args()
    cfg=load_config(args.config); dtype=getattr(torch,cfg.dtype); model=PINN(cfg.model,cfg.domain).to(dtype=dtype)
    load_checkpoint(model,args.checkpoint); model.eval(); t,x,ref=generate_reference(cfg.evaluation_nx,cfg.evaluation_nt,cfg.nu)
    tt,xx=np.meshgrid(t,x,indexing="ij"); raw=np.column_stack([tt.ravel(),xx.ravel()]) if cfg.model.input_order=="tx" else np.column_stack([xx.ravel(),tt.ravel()])
    with torch.no_grad(): pred=model(torch.as_tensor(raw,dtype=dtype)).numpy().reshape(ref.shape)
    e=pred-ref; print(json.dumps({"relative_l2":float(np.linalg.norm(e)/np.linalg.norm(ref)),"mse":float(np.mean(e**2)),"max_absolute_error":float(np.max(np.abs(e)))},indent=2))
if __name__=="__main__": main()
