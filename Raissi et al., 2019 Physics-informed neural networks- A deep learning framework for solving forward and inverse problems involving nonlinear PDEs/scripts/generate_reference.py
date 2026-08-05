from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
# Persist named t/x/u arrays so axis semantics remain explicit.
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.reference import generate_reference
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--output",default="data/burgers_reference.npz"); p.add_argument("--nx",type=int,default=256); p.add_argument("--nt",type=int,default=101); a=p.parse_args()
    t,x,u=generate_reference(a.nx,a.nt); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(out,t=t,x=x,u=u); print(out)
