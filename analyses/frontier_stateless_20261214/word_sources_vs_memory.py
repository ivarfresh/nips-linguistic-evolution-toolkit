import json, glob, sys, pandas as pd, numpy as np
from scipy import stats
sys.path.insert(0,'.')
from analyses.no_self_line_word_sources import word_sources
L='/Users/ivar/Desktop/Research/AI_projects/LLM_evolution/'
SRC={'memory':(L+'nips-linguistic-evolution-toolkit','frontier_mixed_main_20260928','frontier_main_mixed_dyad'),
     'stateless':(L+'nips-worktrees/frontier-stateless-dyads','frontier_stateless_dyads_20261214','frontier_stateless_dyad')}
fr=[]
for s,(root,out,pre) in SRC.items():
    finals={}
    for rec in glob.glob(f'{root}/data/json/noise_experiments/{out}/*_receipt.json'):
        for f in json.load(open(rec))['finals']:
            if f['set'].startswith(pre) and ('opus5_sol' in f['set'] or 'sol_opus5' in f['set']) and f['task_order']!='game': finals[f['path']]=f
    for order in ('game_myth','myth_game'):
        runs=[json.load(open(f"{root}/{p}")) for p,f in finals.items() if f['task_order']==order]
        fam={(r['run_metadata']['replicate_id'],ag):a['model'] for r in runs for ag,a in r['agents'].items()}
        fr.append(word_sources(runs, lambda rep,author,q,a,fam=fam: fam[(q,a)]==fam[(rep,author)]).assign(memory=s,order=order))
df=pd.concat(fr); df['partner_excess']=df.partner_only-df.unseen_only
cols=['own_only','both','partner_only','unseen_only','partner_excess']
print(df.groupby(['memory'])[cols].agg(lambda v:f"{v.mean():.3f} (±{v.std():.3f})").T.to_string())
print(df.groupby(['order','memory'])[['partner_only','unseen_only','partner_excess','own_only']].mean().round(3).to_string())
p=df.pivot_table(index=['order','replicate'],columns='memory',values=['partner_excess','own_only','partner_only'])
for c in ['partner_only','partner_excess','own_only']:
    a,b=p[c]['memory'],p[c]['stateless']; w=stats.wilcoxon(a,b)
    print(f"{c}: memory {a.mean():.3f} -> no memory {b.mean():.3f}; {int((b>a).sum())}/12 twins higher without memory; paired Wilcoxon p={w.pvalue:.3f}")
for s,g in df.groupby('memory'):
    t=stats.wilcoxon(g.partner_only,g.unseen_only); print(f"{s}: partner words above chance in {int((g.partner_only>g.unseen_only).sum())}/12 runs, p={t.pvalue:.3f}")
