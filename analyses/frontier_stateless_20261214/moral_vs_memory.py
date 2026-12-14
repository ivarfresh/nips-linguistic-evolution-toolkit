import json, pandas as pd, numpy as np, glob
from scipy import stats
A='nips-worktrees/frozen-moral-judge/data/analysis/moral_judge_v2_20261211'
ROOTS={'memory':'nips-linguistic-evolution-toolkit','stateless':'nips-worktrees/frontier-stateless-dyads'}
SEND={'none':0,'part':1,'half':2,'most':3,'all':4}; RET={'none':0,'less_than_half':1,'about_sent':1.5,'half':2,'more_than_half':3}
def decisions(path):
    d=json.load(open(path)); out={}
    for e in d['conversation_history']:
        for dy in e.get('dyads') or []:
            for ag,role in (dy.get('roles') or {}).items():
                if role=='investor': out[(e['round'],ag)]=('send',dy['sent']/5)
                elif role=='trustee' and dy.get('received'): out[(e['round'],ag)]=('return',dy['returned']/dy['received'])
    return out
rows=[]
for s in ROOTS:
    base=pd.read_csv(f'{A}/frontier_{s}_dyad_myths.csv').drop(columns='text')
    paths={}
    for rec in glob.glob(f'{ROOTS[s]}/data/json/noise_experiments/*{"mixed_main_20260928" if s=="memory" else "stateless_dyads_20261214"}/*_receipt.json'):
        for f in json.load(open(rec))['finals']: paths[f['path'].split('/')[-1][:-5]]=f"{ROOTS[s]}/{f['path']}"
    dec={r:decisions(paths[r]) for r in base.run_id.unique()}
    for j in ['qwen','deepseek']:
        d=base.merge(pd.read_csv(f'{A}/frontier_{s}_dyad_myths__{j}__k0.csv')[['myth_id','send','return','derived_label']],on='myth_id')
        for _,r in d.iterrows():
            g=r['round'] if r.order=='myth_game' else r['round']+1
            kind,val=dec[r.run_id].get((g,r.agent),(None,np.nan))
            rows.append(dict(memory=s,judge=j,run=r.run_id,twin=r.twin_key,agent=r.agent,family=r.family,label=r.derived_label,
                 ret_more=r['return']=='more_than_half', send_o=SEND.get(r.send,np.nan), ret_o=RET.get(r['return'],np.nan), kind=kind, val=val))
df=pd.DataFrame(rows)
print("Share of myths whose moral says return MORE than half, per run (mean (±std) over 12 runs):")
run=df.groupby(['judge','memory','twin']).ret_more.mean().unstack('memory')
for j,g in run.groupby(level=0):
    w=stats.wilcoxon(g.memory,g.stateless)
    print(f"  {j:8s} memory {g.memory.mean():.2f} (±{g.memory.std():.2f})  no-memory {g.stateless.mean():.2f} (±{g.stateless.std():.2f})  paired Wilcoxon p={w.pvalue:.3f}, {int((g.stateless<g.memory).sum())}/12 twins lower")
print("\nBy family (qwen, share return>half):"); print(df[df.judge=='qwen'].groupby(['family','memory']).ret_more.mean().unstack().round(2))
print("\nMoral -> agent's next move (Spearman; send moral vs next send, return moral vs next return share):")
for (j,s),g in df.groupby(['judge','memory']):
    out=[]
    for kind,col in (('send','send_o'),('return','ret_o')):
        h=g[(g.kind==kind)].dropna(subset=[col,'val'])
        rho,p=stats.spearmanr(h[col],h.val) if h[col].nunique()>1 and h.val.nunique()>1 else (np.nan,np.nan)
        # within-agent: demean by run x agent
        h=h.assign(x=h[col]-h.groupby(['run','agent'])[col].transform('mean'),y=h.val-h.groupby(['run','agent']).val.transform('mean'))
        rw,pw=stats.spearmanr(h.x,h.y) if h.x.std()>0 and h.y.std()>0 else (np.nan,np.nan)
        out.append(f"{kind}: n={len(h)} rho={rho:.2f} (p={p:.3f}) within-agent rho={rw:.2f} (p={pw:.3f}) next-move sd={h.val.std():.2f}")
    print(f"  {j:8s} {s:9s} | "+" | ".join(out))
