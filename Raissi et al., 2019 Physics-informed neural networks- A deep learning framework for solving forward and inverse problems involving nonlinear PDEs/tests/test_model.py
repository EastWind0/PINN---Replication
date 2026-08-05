import torch
from src.config import DomainConfig, ModelConfig
from src.model import PINN

# Guard the public tensor shape and the project-wide (t,x) convention.
def test_shape_normalization_and_input_order():
    model=PINN(ModelConfig(hidden_layers=2,width=8,input_order="tx"),DomainConfig()).double()
    assert model(torch.zeros(7,2,dtype=torch.float64)).shape==(7,1)
    assert torch.allclose(model.lower,torch.tensor([0.,-1.],dtype=torch.float64))
