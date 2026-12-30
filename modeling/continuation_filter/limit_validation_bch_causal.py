from __future__ import annotations
import sys, json, gc, shutil, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'research/coverage')); sys.path.insert(0,str(ROOT/'modeling/BTCUSDT')); sys.path.insert(0,str(ROOT/'modeling/trend_filter'))
from generate_portfolio import GAP, CONFIGS
from limit_model import simulate_limit
import analyze_all as tfa
HERE=ROOT/'modeling/continuation_filter/out'
TICKS=json.loads((ROOT/'modeling/all_pairs/ticks.json').read_text())
def tick(sym):
    rec=TICKS[sym]
    for cat in ('linear','spot'):
        if cat in rec and rec[cat].get('tickSize'): return float(rec[cat]['tickSize'])
    raise KeyError(sym)
def metr(t):
    if t.empty: return dict(n=0,tp=0,sl=0,timeout=0,net=0.0,dd=0.0,max_losses=0)
    x=t.sort_values('entry_ts'); p=x.pnl_pct.to_numpy(float)
    eq=np.r_[0.0,np.cumsum(x.sort_values('exit_ts').pnl_pct.to_numpy(float))]
    dd=float(np.max(np.maximum.accumulate(eq)-eq)); best=cur=0
    for v in p:
        if v<0: cur+=1; best=max(best,cur)
        else: cur=0
    return dict(n=len(x),tp=int((x.exit_type=='tp').sum()),sl=int((x.exit_type=='sl').sum()),
                timeout=int((x.exit_type=='timeout').sum()),net=round(float(p.sum()),2),dd=round(dd,2),max_losses=int(best))
CANDS=[
 ('drawdown_240m',-0.015,'<'),('drawdown_240m',-0.0175,'<'),('drawdown_240m',-0.02,'<'),('drawdown_240m',-0.0225,'<'),('drawdown_240m',-0.025,'<'),
 ('drawdown_60m',-0.0125,'<'),('drawdown_60m',-0.01,'<'),('drawdown_60m',-0.0075,'<'),
 ('ret_1440m',-0.01,'<'),('ret_1440m',-0.015,'<'),('ret_1440m',-0.02,'<'),('ret_1440m',-0.025,'<'),
 ('streak_dn_15m',2,'>='),('streak_dn_15m',3,'>='),('streak_dn_15m',4,'>='),
 ('atr_stretch_5m_ema20',-1.0,'<'),('atr_stretch_5m_ema20',-0.75,'<'),
 ('rsi14_15m',30,'<'),('rsi14_15m',25,'<'),
 ('pct_stretch_2h_ema20',-0.01,'<'),('boll_z_15m_n20',-2.0,'<'),('atr_stretch_15m_ema20',-2.5,'<'),
]
sym='BCHUSDT'; cfg='BCH_FB1'; c=[c for c in CONFIGS[sym] if c['name']==cfg][0]
arrays,intdfs,_=tfa.build_symbol_data(sym,[])
gap=np.flatnonzero(np.diff(np.asarray(arrays['ts']))>GAP*1000)
sigz=np.load(HERE/f'{sym}_signals.npz'); sf=pd.read_csv(HERE/f'{sym}_signal_features.csv'); sf=sf[sf['config']==cfg].set_index('ts')
s_ts=sigz[f'{cfg}_ts']; s_dir=sigz[f'{cfg}_dir']; s_px=sigz[f'{cfg}_px']
base=simulate_limit(s_ts,s_dir,s_px,arrays,gap,T=5,N=5,tick=tick(sym),fee_market=16.0,fee_limit=6.4,tp=float(c['tp']),sl=float(c['sl']),max_hold=172800)
bm=metr(base); by=pd.to_datetime(base.entry_ts,unit='ms',utc=True).dt.year
bynet={y:round(float(base.pnl_pct[by==y].sum()),2) for y in (2024,2025,2026)}
rows=[dict(filter='baseline_limit',cut_n=0,**bm,delta_net=0,delta_tp=0,delta_2024=0,delta_2025=0,delta_2026=0)]
for feat,th,op in CANDS:
    vals=sf.reindex(s_ts)[feat].to_numpy(float)
    m=(np.isfinite(vals)&(vals<th)) if op=='<' else (np.isfinite(vals)&(vals>=th))
    t=simulate_limit(s_ts[~m],s_dir[~m],s_px[~m],arrays,gap,T=5,N=5,tick=tick(sym),fee_market=16.0,fee_limit=6.4,tp=float(c['tp']),sl=float(c['sl']),max_hold=172800)
    fm=metr(t); fy=pd.to_datetime(t.entry_ts,unit='ms',utc=True).dt.year
    fynet={y:round(float(t.pnl_pct[fy==y].sum()),2) for y in (2024,2025,2026)}
    rows.append(dict(filter=f'{feat} {op} {th}',cut_n=int(m.sum()),**fm,delta_net=round(fm['net']-bm['net'],2),delta_tp=fm['tp']-bm['tp'],
                     delta_2024=round(fynet[2024]-bynet[2024],2),delta_2025=round(fynet[2025]-bynet[2025],2),delta_2026=round(fynet[2026]-bynet[2026],2)))
df=pd.DataFrame(rows); pd.set_option('display.width',220); print(df.to_string(index=False))
df.to_csv(ROOT/'modeling/continuation_filter/out/limit_validation_bch_causal.csv', index=False)
