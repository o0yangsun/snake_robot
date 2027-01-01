import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from pathlib import Path
plt.rcParams["font.sans-serif"]=["Microsoft YaHei"]
out=Path(__file__).parent/"results"
fig,ax=plt.subplots(figsize=(10,4.4))
for i,(l,r) in enumerate([(0,3),(3,8),(8,11),(11,16)]):
    ax.axvspan(l,r,color=["#e6f4f4","#fff2df"][i%2])
    ax.text((l+r)/2,415,["A1","B1","A2","B2"][i],ha="center",weight="bold")
a=np.loadtxt(out/"ab_ringservo/trace.csv",delimiter=",",skiprows=1)
ax.plot(a[:,0],a[:,4]*1000,"--",color="#203853",label="理论输送量",lw=2)
ax.plot(a[:,0],a[:,5]*1000,color="#007e80",label="实体环与反馈控制",lw=2.4)
ax.set(xlim=(0,16),ylim=(-5,455),xlabel="时间（秒）",ylabel="累计输送量（毫米）")
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",alpha=.23)
ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(0,.91))
fig.tight_layout()
fig.savefig(out/"ab_ringservo/feed.png",dpi=135)
