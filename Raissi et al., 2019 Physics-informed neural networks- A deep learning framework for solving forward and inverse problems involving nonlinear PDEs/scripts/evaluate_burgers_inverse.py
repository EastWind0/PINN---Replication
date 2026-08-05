from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.inverse import InverseBurgersModel
from src.inverse_config import load_inverse_config
from src.inverse_trainer import load_inverse_checkpoint
from src.model import PINN
from src.reference import generate_reference

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",required=True); p.add_argument("--checkpoint",required=True); p.add_argument("--device",default="cpu"); a=p.parse_args()
    cfg=load_inverse_config(a.config); device=torch.device(a.device); dtype=getattr(torch,cfg.dtype)
    solution=PINN(cfg.model,cfg.domain).to(device=device,dtype=dtype)
    model=InverseBurgersModel(solution,cfg.physics.lambda1,cfg.physics.lambda2_init,cfg.physics.lambda2_trainable,cfg.physics.parameterization,cfg.physics.positivity_epsilon).to(device=device,dtype=dtype)
    load_inverse_checkpoint(model,a.checkpoint,map_location=device); model.eval()
    t,x,reference=generate_reference(cfg.reference_nx,cfg.reference_nt,cfg.physics.lambda2_true)
    tt,xx=np.meshgrid(t,x,indexing="ij"); grid=np.column_stack([tt.ravel(),xx.ravel()]) if cfg.model.input_order=="tx" else np.column_stack([xx.ravel(),tt.ravel()])
    with torch.no_grad(): prediction=model(torch.as_tensor(grid,dtype=dtype,device=device)).cpu().numpy().reshape(reference.shape)
    error=prediction-reference; estimate=float(model.lambda2.detach())
    print(json.dumps({"lambda2_true":cfg.physics.lambda2_true,"lambda2_estimated":estimate,
        "lambda2_absolute_error":abs(estimate-cfg.physics.lambda2_true),
        "lambda2_relative_error":abs(estimate-cfg.physics.lambda2_true)/abs(cfg.physics.lambda2_true),
        "solution_relative_l2":float(np.linalg.norm(error)/np.linalg.norm(reference)),
        "solution_mse":float(np.mean(error**2)),"solution_max_absolute_error":float(np.max(np.abs(error)))},indent=2))
if __name__=="__main__": main()

