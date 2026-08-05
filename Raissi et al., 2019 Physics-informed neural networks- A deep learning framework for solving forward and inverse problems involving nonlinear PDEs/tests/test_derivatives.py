import torch
from src.physics import derivatives, burgers_residual

class Exact(torch.nn.Module):
    # Analytic u=t*x^2 supplies known first and second derivatives.
    input_order="tx"
    def forward(self,z): return z[:,0:1]*z[:,1:2]**2

# Compare autograd terms and the full residual against closed-form values.
def test_analytic_derivatives_and_residual():
    z=torch.tensor([[.2,.3],[.7,-.4]],dtype=torch.float64,requires_grad=True); u=Exact()(z)
    ut,ux,uxx=derivatives(u,z,"tx")
    assert torch.allclose(ut,z[:,1:2]**2)
    assert torch.allclose(ux,2*z[:,0:1]*z[:,1:2])
    assert torch.allclose(uxx,2*z[:,0:1])
    nu=.1; expected=ut+u*ux-nu*uxx
    assert torch.allclose(burgers_residual(Exact(),z,nu),expected)
