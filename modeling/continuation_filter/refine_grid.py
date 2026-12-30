#!/usr/bin/env python3
"""Refined parameter grid around promising continuation filters."""
from __future__ import annotations
import gc, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'research/coverage'))
sys.path.insert(0, str(ROOT / 'modeling/BTCUSDT')); sys.path.insert(0, str(ROOT / 'modeling/trend_filter'))
from generate_portfolio import GAP, CONFIGS  # noqa
from limit_model import simulate_market  # noqa
import analyze_all as tfa  # noqa
HERE = Path(__file__).resolve().parent / 'out'
BASE = pd.read_csv(HERE / 'baseline_trades.csv')

CONDS = []
# DOGE_R1 returns + runup refined high thresholds
for h in [60,120,240,480,720,1440,2880,4320,10080]:
    for th in [0.04,0.06,0.08,0.10,0.12,0.15,0.18,0.25]:
        CONDS.append(dict(symbol='DOGEUSDT',config='DOGE_R1',family='return',feature=f'ret_{h}m',tf='5m',param=f'h={h}',threshold=th,op='>'))
for w in [60,240,720,1440,10080]:
    for th in [0.06,0.08,0.10,0.12,0.15,0.20,0.25]:
        CONDS.append(dict(symbol='DOGEUSDT',config='DOGE_R1',family='runup',feature=f'runup_{w}m',tf='5m',param=f'w={w}',threshold=th,op='>'))
# OP_FS1 short-term oversold / return refined
for th in [55,50,45,42,40,38,36,35,34,32,30,28,25,22]:
    CONDS.append(dict(symbol='OPUSDT',config='OP_FS1',family='rsi',feature='rsi14_5m',tf='5m',param='rsi_th',threshold=th,op='<'))
for th in [-0.5,-0.75,-1.0,-1.25,-1.5,-1.75,-2.0,-2.25,-2.5,-2.75,-3.0,-3.5,-4.0]:
    CONDS.append(dict(symbol='OPUSDT',config='OP_FS1',family='atr_stretch',feature='atr_stretch_5m_ema20',tf='5m',param='ema=20',threshold=th,op='<'))
for th in [-0.003,-0.004,-0.005,-0.006,-0.0075,-0.009,-0.010,-0.012,-0.015,-0.018,-0.020,-0.025]:
    CONDS.append(dict(symbol='OPUSDT',config='OP_FS1',family='pct_stretch',feature='pct_stretch_5m_ema20',tf='5m',param='ema=20',threshold=th,op='<'))
for th in [-0.005,-0.0075,-0.010,-0.0125,-0.015,-0.0175,-0.020,-0.025,-0.030,-0.040,-0.050]:
    CONDS.append(dict(symbol='OPUSDT',config='OP_FS1',family='return',feature='ret_120m',tf='5m',param='h=120',threshold=th,op='<'))
for th in [0.03,0.05,0.07,0.10,0.12,0.15,0.18,0.20,0.25,0.30]:
    CONDS.append(dict(symbol='OPUSDT',config='OP_FS1',family='range_pos',feature='range_pos_720m',tf='5m',param='w=720',threshold=th,op='<'))
# DOGE_S1 drawdown refined
for th in [-0.04,-0.05,-0.06,-0.07,-0.08,-0.09,-0.10,-0.11,-0.12,-0.14,-0.16,-0.20,-0.25]:
    CONDS.append(dict(symbol='DOGEUSDT',config='DOGE_S1',family='drawdown',feature='drawdown_4320m',tf='5m',param='w=4320',threshold=th,op='<'))
C=pd.DataFrame(CONDS)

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

rows=[]; t0=time.time()
for sym in ['DOGEUSDT','OPUSDT']:
    arrays,intdfs,_=tfa.build_symbol_data(sym,[])
    gap=np.flatnonzero(np.diff(np.asarray(arrays['ts']))>GAP*1000)
    sigz=np.load(HERE/f'{sym}_signals.npz')
    sf_all=pd.read_csv(HERE/f'{sym}_signal_features.csv')
    b=pd.read_csv(HERE/f'{sym}_baseline_trades.csv')
    for cfg in CONFIGS[sym]:
        name=cfg['name']
        sf=sf_all[sf_all['config']==name].set_index('ts')
        s_ts=sigz[f'{name}_ts']; s_dir=sigz[f'{name}_dir']; s_px=sigz[f'{name}_px']
        base=simulate_market(s_ts,s_dir,s_px,arrays,gap,fee=16.0,tp=float(cfg['tp']),sl=float(cfg['sl']),max_hold=172800)
        bm=metr(base); by=pd.to_datetime(base.entry_ts,unit='ms',utc=True).dt.year
        bynet={y:round(float(base.pnl_pct[by==y].sum()),2) for y in (2024,2025,2026)}
        sub=C[C.config==name]
        if sub.empty: continue
        # event baseline merged
        em=sf.copy()
        # baseline trades event features via entry_ts
        bcfg=b[b.config==name].merge(sf,left_on='entry_ts',right_index=True,how='left')
        cache={}
        for r in sub.itertuples():
            feat=r.feature
            if feat not in cache: cache[feat]=sf.reindex(s_ts)[feat].to_numpy(float)
            vals=cache[feat]; th=float(r.threshold)
            if r.op=='>': mask=np.isfinite(vals)&(vals>th)
            else: mask=np.isfinite(vals)&(vals<th)
            keep=~mask
            t=simulate_market(s_ts[keep],s_dir[keep],s_px[keep],arrays,gap,fee=16.0,tp=float(cfg['tp']),sl=float(cfg['sl']),max_hold=172800)
            fm=metr(t); fy=pd.to_datetime(t.entry_ts,unit='ms',utc=True).dt.year
            fynet={y:round(float(t.pnl_pct[fy==y].sum()),2) for y in (2024,2025,2026)}
            # event stats on baseline trades
            ev=bcfg[feat].to_numpy(float)
            emask=(np.isfinite(ev)&(ev>th)) if r.op=='>' else (np.isfinite(ev)&(ev<th))
            ex=bcfg[emask]; kp=bcfg[~emask]
            cp=ex.pnl_pct.to_numpy(float); kpp=kp.pnl_pct.to_numpy(float)
            p=stats.ttest_ind(cp,kpp,equal_var=False,alternative='less').pvalue if len(cp)>=2 and len(kpp)>=2 else np.nan
            rows.append(dict(symbol=sym,config=name,family=r.family,feature=feat,tf=r.tf,param=r.param,threshold=th,op=r.op,
                cut_n=int(emask.sum()),cut_tp=int((ex.exit_type=='tp').sum()),cut_net=round(float(cp.sum()),2) if len(cp) else 0.0,
                p_ttest=float(p) if np.isfinite(p) else np.nan,
                n=fm['n'],tp=fm['tp'],net=fm['net'],delta_net=round(fm['net']-bm['net'],2),delta_tp=fm['tp']-bm['tp'],
                dd=fm['dd'],max_losses=fm['max_losses'],
                delta_2024=round(fynet[2024]-bynet[2024],2),delta_2025=round(fynet[2025]-bynet[2025],2),delta_2026=round(fynet[2026]-bynet[2026],2)))
    print(sym,'done',round(time.time()-t0,1),flush=True)
    del arrays,intdfs,sigz,sf_all;gc.collect();shutil.rmtree(tfa.TMP_ROOT/sym,ignore_errors=True)
df=pd.DataFrame(rows); df.to_csv(HERE/'refined_grid.csv',index=False)
print('saved',df.shape)
