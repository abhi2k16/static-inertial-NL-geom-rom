"""Run replay_matched_p4.py first. Read-only audit of sealed predictions and generation of two vector figures."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
figs = base / "figures"
root = base.parent
g = root / "results/matched7/G"
read = lambda p: json.loads(p.read_text())
d = read(g / "score.json")
names = sorted(d["per_start"])
arms = ["A7", "C7"]
col = ["#14588B", "#BD481C"]
mpl.rcParams.update({"font.family":"Times New Roman", "mathtext.fontset":"stix",
    "font.size":10, "axes.spines.right":False, "axes.spines.top":False,
    "axes.edgecolor":"#84939b", "axes.linewidth":.6, "pdf.fonttype":42,
    "xtick.major.size":2, "ytick.major.size":2, "axes.titleweight":"bold"})
files = read(g / "manifest.json")["sha256"]
assert set(files) == {p.name for p in (g/"pred").glob("*.npz")} and len(files)==160
for folder, entries in [(g/"pred", files), (root,read(root/"matched7_prosp_lock.json")["files"])]:
    for n,h in entries.items():
        assert hashlib.sha256((folder/n).read_bytes()).hexdigest()==h,n
assert d["primary_grid"] == 4
scores = np.array([d["summary_by_grid"]["4"]["margin"][a+"_S"] for a in arms])
for i,n in enumerate(names):
    ref = np.load(g/f"reference/{n}_k4.npz")["q"][:,[0,2,4]]
    for a,arm in enumerate(arms):
        y = np.load(g/f"pred/{arm}_s1_{n}.npz")["q"][:,:3]
        z = d["per_start"][n]["scores"]["4"][arm]
        assert not any(z["weak"])
        err = 100*np.sqrt(np.mean((y-ref)**2,axis=0))/np.max(abs(ref),axis=0)
        np.testing.assert_allclose(err,z["own_peak_pct"],atol=1e-10)
        np.testing.assert_allclose(err.max(),scores[a,i])
def save(fig, name):
    fig.savefig(figs/(name+".pdf"),bbox_inches="tight",pad_inches=.04)
    plt.close(fig)

fig,(ax,bx)=plt.subplots(2,1,figsize=(6.45,4.45),gridspec_kw={"height_ratios":[2,1],"hspace":.72})
x=np.arange(16)
for j,title in enumerate(["Mixed bending","Mode 3 dominant","Mode 5 dominant","Initial velocity"]):
    if j%2==0:ax.axvspan(4*j-.5,4*j+3.5,color="#EDF2F6",zorder=-2)
    ax.text(4*j+1.5,1.09,title,ha="center",fontsize=9)
ax.vlines(x,*scores,color="#91a0a8",lw=1.6)
for i,mark in enumerate(["o","D"]):
    ax.scatter(x,scores[i],marker=mark,s=21,color=col[i],zorder=3,label=["Static","Calibrated"][i])
ax.axhline(1,color="#444444",ls="--",lw=.9)
ax.set(xticks=x,xticklabels=names,xlim=(-.5,15.5),ylim=(0,1.2),ylabel="Score $S$",yticks=[0,.25,.5,.75,1])
ax.tick_params(axis="x",labelsize=8)
ax.set_title("(a)  Paired errors relative to the tolerance",loc="left",fontsize=10,pad=10)
ax.legend(loc="lower right",bbox_to_anchor=(1,1.016),frameon=False,ncol=2,handletextpad=.15,columnspacing=.6,fontsize=9)
c=d["costs_cpu_s"]
bx.set_title("(b)  CPU time for 16 predictions, including model construction",loc="left",fontsize=10,pad=21)
left=np.zeros(2)
for k,label,shade in zip(["H","P","T","predict"],["Static build","FE decay","Calibration","Predictions"],["#7A8793","#BA552D","#DEA64C","#185983"]):
    w=np.array([c["sum_a_j"],c["sum_c_j"]]) if k=="predict" else np.array([c[k] if k=="H" else 0,c[k]])
    bx.barh([1,0],w,left=left,height=.63,color=shade,label=label)
    for i,v in enumerate(w):
        if v>40:bx.text(left[i]+v/2,1-i,f"{v:.1f}",color="#272727" if k=="T" else "white",ha="center",va="center",fontsize=9)
    left+=w
for i,total in enumerate(left):bx.text(total+10,1-i,f"{total:.1f}",va="center",weight="bold")
bx.set(yticks=[1,0],yticklabels=["Static","Calibrated"],xlim=(0,1090),xlabel="Process CPU time (s)")
bx.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=4,frameon=False,fontsize=9,borderaxespad=0)
save(fig,"matched_comparison")

worst=names[np.argmax(scores.max(axis=0))]
assert worst=="G10"
p4=np.load(figs/"matched_p4_replay.npz")
fig,axes=plt.subplots(2,2,figsize=(6.38,3.55),sharex=True,gridspec_kw={"wspace":.32,"hspace":.28})
t=np.arange(5121)/64
for i,n in enumerate(["P4",worst]):
    fe=np.load(root/"results/stage1/purchase/P4.npz" if i==0 else g/f"reference/{n}_k4.npz")["q"][:,4]
    peak=max(abs(fe))
    top,bot=axes[:,i]
    top.set_title(["(a)  Training decay","(b)  Evaluation initial condition with the largest score"][i],loc="left",fontsize=10,pad=7)
    top.plot(t,fe/peak,color="#334959",lw=.65)
    top.set(ylim=(-1.05,1.05),yticks=[-1,0,1])
    for a in [1,0]:
        arm=arms[a]
        y=(p4[arm] if i==0 else np.load(g/f"pred/{arm}_s1_{n}.npz")["q"])[:,2]
        z=100*(y-fe)/peak
        if not i:
            m=read(g.parent/"m2_record.json")["seeds"]["1"]
            np.testing.assert_allclose(np.mean(z*z)**.5,m["own_peak_pct_"+["before","after"][a]][2],atol=1e-9)
        bot.plot(t,z,lw=.75,color=col[a],label=["Static","Calibrated"][a])
    bot.set(xlim=(0,80),xticks=[0,20,40,60,80],xlabel="Time (ms)")
    if not i:
        top.set_ylabel("FE $q_5$ / peak")
        bot.set_ylabel("Signed error (%)")
    bot.legend(loc="upper right",frameon=False,ncol=2,fontsize=8,columnspacing=.8,handlelength=1.2)
save(fig,"matched_histories")
