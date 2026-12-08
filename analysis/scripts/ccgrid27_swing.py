"""Savings by third of windows ranked by mean daily swing, at 6 h, and the AWRT split, printed.

Run from the testbed root: python analysis/scripts/ccgrid27_swing.py
"""
import pandas as pd, numpy as np, sys
sys.path.insert(0,"analysis/scripts")
from ccgrid27_data import signal, HORIZON
D="analysis/outputs/ccgrid27-analysis/"
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
p=pd.read_csv(D+"pairs.csv"); o=pd.read_csv(D+"offline.csv"); o=o[o.hours==6]
rows=[]
for t,pth in p.groupby("trace").environmental_trace.first().items():
    c=signal(pth); x=c["values"][np.searchsorted(c["times"],np.arange(0,HORIZON,900),side="right")-1]
    d=x[:len(x)//96*96].reshape(-1,96); rows.append(dict(trace=t,swing=100*((d.max(1)-d.min(1))/d.mean(1)).mean()))
sw=pd.DataFrame(rows); sw["tercile"]=pd.qcut(sw.swing,3,labels=["low","mid","high"])
print(sw.groupby("tercile").swing.agg(["min","max"]).round(0)); print(sw.merge(p[["trace","zone"]].drop_duplicates()).groupby(["tercile","zone"]).size().unstack())
cols={"easy-cr_kf_h06":"CR kf","cats_kf_h06":"CATS kf","easy-cr_pd_h06":"CR pd","cats_pd_h06":"CATS pd"}
w=p[p.config.isin(cols)].pivot_table(index=["workload","trace"],columns="config",values="saving_pct").rename(columns=cols)
r=p[p.config.isin(cols)].pivot_table(index=["workload","trace"],columns="config",values="response_pct").rename(columns=lambda c:"awrt "+cols[c])
m=o.set_index(["workload","trace"])[["bound_saving_pct","saving_pct"]].rename(columns={"bound_saving_pct":"bound","saving_pct":"offline"}).join(w).join(r).reset_index().merge(sw)
print("pooled medians"); print(m.groupby("tercile",observed=True)[["swing","bound","offline","CATS kf","CR kf","CATS pd","CR pd","awrt CATS kf","awrt CR kf"]].median().round(2))
print("per workload"); print(m.groupby(["workload","tercile"],observed=True)[["bound","offline","CATS kf","CR kf","CATS pd","CR pd"]].median().round(2))
print("losses per tercile (of 36)"); print(m.groupby("tercile",observed=True)[["CATS kf","CR kf","CATS pd","CR pd"]].agg(lambda s:(s<0).sum()))
dc=pd.read_csv(D+"delay_cost.csv")
print(dc.groupby(["policy","forecast","workload"])[["awrt_change_pct","chosen_delay_pct","delayed_rest_pct","others_pct"]].median().round(1))
m=m.merge(p[["trace","zone"]].drop_duplicates())
rc=lambda g,a,b: g[a].rank().corr(g[b].rank())
print("within-zone rank corr with swing")
print(m.groupby("zone").apply(lambda g: pd.Series({k:rc(g,"swing",k) for k in ["bound","offline","CATS kf","CR kf","CATS pd","CR pd"]})).round(2))
m["ratio"]=m.offline/m.bound
print(m.groupby("tercile",observed=True).ratio.median().round(3))
print(dc[dc.forecast=="known_future"].groupby(["policy","workload"])[["awrt_change_pct","chosen_delay_pct","delayed_rest_pct","others_pct"]].median().round(2))
