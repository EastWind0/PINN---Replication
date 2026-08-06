from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
runs={"M3.4 ReLoBRaLo":root/"results/inverse_iii_ablation_m34_relobralo_softplus_40000_cpu","M4 ConFIG":root/"results/inverse_iii_ablation_m4_config_softplus_40000_cpu","M5 hybrid":root/"results/inverse_iii_m5_relobralo4000_config36000_softplus_40000_cpu"}
out=root/"results/inverse_iii_m5_hybrid_summary"; out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(1,2,figsize=(12,4.5))
for label,path in runs.items():
 p=np.loadtxt(path/"parameters.csv",delimiter=",",skiprows=1); l=np.loadtxt(path/"loss.csv",delimiter=",",skiprows=1)
 ax[0].plot(p[:,0],p[:,1],label=label+" alpha1"); ax[0].plot(p[:,0],p[:,2],"--",label=label+" alpha2"); ax[1].semilogy(l[:,0],l[:,1],label=label)
ax[0].axhline(2,color="k",lw=.8); ax[0].axhline(1,color="k",lw=.8); ax[0].axvline(4000,color="r",ls=":",label="M5 switch"); ax[1].axvline(4000,color="r",ls=":")
ax[0].set(xlabel="iteration",ylabel="diffusivity",title="Parameter trajectories"); ax[1].set(xlabel="iteration",ylabel="total loss",title="Loss curves"); ax[0].legend(fontsize=7,ncol=2); ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(out/"m5_parameters_and_loss.png",dpi=200); plt.close(fig)
m5=runs["M5 hybrid"]; w=np.loadtxt(m5/"relobralo_weights.csv",delimiter=",",skiprows=1); d=np.loadtxt(m5/"config_dots.csv",delimiter=",",skiprows=1)
fig,ax=plt.subplots(1,2,figsize=(12,4.5)); mask=w[:,0]<4000
for i,name in enumerate(("BC","data","PDE"),1): ax[0].plot(w[mask,0],w[mask,i],label=name)
mask=d[:,0]>=4000
for i,name in enumerate(("BC","data","PDE"),1): ax[1].semilogy(d[mask,0],d[mask,i],label=name)
ax[0].set(xlabel="iteration",ylabel="weight",title="Phase 1: ReLoBRaLo weights"); ax[1].set(xlabel="iteration",ylabel="gradient dot product",title="Phase 2: ConFIG alignment"); ax[0].legend(); ax[1].legend(); fig.tight_layout(); fig.savefig(out/"m5_phase_diagnostics.png",dpi=200)
print(out)
