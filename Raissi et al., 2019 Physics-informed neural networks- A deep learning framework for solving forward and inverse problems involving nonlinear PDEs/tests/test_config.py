import math
from src.config import load_config
# Ensure critical PDE semantics survive YAML parsing.
def test_baseline_config_semantics():
    c=load_config("configs/burgers_baseline.yaml")
    assert c.model.input_order=="tx" and math.isclose(c.nu,.01/math.pi)
    assert (c.domain.t_min,c.domain.x_min)==(0.,-1.)
