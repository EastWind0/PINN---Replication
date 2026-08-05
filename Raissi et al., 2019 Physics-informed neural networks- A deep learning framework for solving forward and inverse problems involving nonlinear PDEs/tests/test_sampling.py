import torch
from src.config import DomainConfig
from src.sampling import sample_training_points

# Check geometry, shape, bounds, and exact seed reproducibility together.
def test_sampling_ranges_and_reproducibility():
    kw=dict(domain=DomainConfig(),n_ic=5,n_bc_each=6,n_f=20,seed=7,dtype=torch.float64,device=torch.device("cpu"),input_order="tx")
    a=sample_training_points(**kw); b=sample_training_points(**kw)
    assert all(torch.equal(a[k],b[k]) for k in a)
    assert torch.all(a["ic"][:,0]==0) and torch.all(a["left"][:,1]==-1) and torch.all(a["right"][:,1]==1)
    assert a["interior"].shape==(20,2) and torch.all((a["interior"][:,0]>=0)&(a["interior"][:,0]<=1))
