# Reference data

No supervised interior labels are used during training. By default, evaluation uses
`src.reference.generate_reference`, a method-of-lines solution with centered spatial
differences, homogeneous Dirichlet boundaries, and SciPy's implicit BDF integrator.
Run `python scripts/generate_reference.py` to persist the reference as NPZ.

