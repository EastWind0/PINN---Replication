import math, torch
from src.config import load_config
from src.model import PINN
from src.sampling import sample_training_points
from src.trainer import Trainer, load_checkpoint, set_seed

# Exercise both optimizers and verify a checkpoint prediction round trip.
def test_adam_lbfgs_save_reload(tmp_path):
    c=load_config("configs/burgers_smoke.yaml"); c.training.adam_steps=2; c.training.lbfgs_max_iter=1; c.training.log_every=1
    set_seed(c.seed); m=PINN(c.model,c.domain).double(); pts=sample_training_points(c.domain,5,5,10,c.seed,torch.float64,torch.device("cpu"),"tx")
    tr=Trainer(m,pts,c.training,c.nu,tmp_path/"checkpoints"); stats=tr.train(); tr.save(tmp_path,stats)
    assert stats["lbfgs_closure_calls"]>0 and all(math.isfinite(r["total"]) for r in tr.history)
    assert (tmp_path/"checkpoints"/"progress.pt").exists()
    clone=PINN(c.model,c.domain).double(); load_checkpoint(clone,tmp_path/"checkpoints"/"final.pt")
    probe=torch.tensor([[.2,.1]],dtype=torch.float64); assert torch.allclose(m(probe),clone(probe))
