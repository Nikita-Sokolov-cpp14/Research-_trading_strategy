#!/usr/bin/env python3
"""Refined grids for promising configs beyond JUP/OP/DOGE."""
from __future__ import annotations
import gc, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'research/coverage'))
sys.path.insert(0,str(ROOT/'modeling/BTCUSDT')); sys.path.insert(0,str(ROOT/'modeling/trend_filter'))
from generate_portfolio import GAP, CONFIGS
from limit_model import simulate_market
import analyze_all as tfa

HERE=Path(__file__).resolve().parent/'out'
BASE=pd.read_csv(HERE/'baseline_trades.csv')
CONDS=[]
def add(sym,cfg,fam,feat,tf,param,ths,op):
    for th in ths:
        CONDS.append(dict(symbol=sym,config=cfg,family=fam,feature=feat,tf=tf,param=param,threshold=th,op=op))

# NEAR_NL1 short: returns & drawdown
for h in [120,240,480,720,1440,2880,4320,10080]:
    ths=[-x for x in [0.005,0.01,0.015,0.02,0.025,0.03,0.04,0.05,0.075,0.10,0.12,0.15,0.20]]
    add('NEARUSDT','NEAR_NL1','return',f'ret_{h}m','5m',f'h={h}',ths,'<')
for w in [240,720,1440,4320,10080]:
    ths=[-x for x in [0.02,0.03,0.04,0.05,0.06,0.075,0.08,0.10,0.12,0.15,0.20]]
    add('NEARUSDT','NEAR_NL1','drawdown',f'drawdown_{w}m','5m',f'w={w}',ths,'<')

# BCH_FB1 short: returns, drawdown, atr_stretch
for h in [60,120,240,480,720,1440,2880,4320]:
    ths=[-x for x in [0.005,0.01,0.015,0.02,0.025,0.03,0.04,0.05,0.075,0.10,0.15,0.20]]
    add('BCHUSDT','BCH_FB1','return',f'ret_{h}m','5m',f'h={h}',ths,'<')
for w in [60,240,720,1440,4320]:
    ths=[-x for x in [0.01,0.015,0.02,0.025,0.03,0.04,0.05,0.075,0.10,0.15,0.20]]
    add('BCHUSDT','BCH_FB1','drawdown',f'drawdown_{w}m','5m',f'w={w}',ths,'<')
for tf in ['5m','15m','30m']:
    for ema in [20,50]:
        ths=[-x for x in [0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.5,3.0,4.0]]
        add('BCHUSDT','BCH_FB1','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',ths,'<')

# BTC_S1 short: stretch 5m/15m/30m/1h
for tf in ['5m','15m','30m','1h']:
    for ema in [20,50]:
        ths=[-x for x in [0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.5,4.0]]
        add('BTCUSDT','BTC_S1','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',ths,'<')
    for ema in [20,50]:
        ths=[-x for x in [0.005,0.0075,0.01,0.0125,0.015,0.02,0.025,0.03,0.04,0.05]]
        add('BTCUSDT','BTC_S1','pct_stretch',f'pct_stretch_{tf}_ema{ema}',tf,f'ema={ema}',ths,'<')
for tf in ['5m','15m','30m']:
    ths=list(range(20,46,2))
    add('BTCUSDT','BTC_S1','rsi',f'rsi14_{tf}',tf,'rsi_th',ths,'<')

# PEPE_F1 short: returns, drawdown, atr_stretch
for h in [60,120,240,480,720,1440,2880,4320,10080]:
    ths=[-x for x in [0.005,0.0075,0.01,0.015,0.02,0.025,0.03,0.04,0.05,0.075,0.10]]
    add('1000PEPEUSDT','PEPE_F1','return',f'ret_{h}m','5m',f'h={h}',ths,'<')
for w in [240,720,1440,4320,10080]:
    ths=[-x for x in [0.01,0.015,0.02,0.025,0.03,0.04,0.05,0.06,0.08,0.10]]
    add('1000PEPEUSDT','PEPE_F1','drawdown',f'drawdown_{w}m','5m',f'w={w}',ths,'<')
for tf in ['15m','30m','1h','2h','4h','8h']:
    for ema in [20,50]:
        ths=[-x for x in [0.25,0.5,0.75,1.0,1.5,2.0]]
        add('1000PEPEUSDT','PEPE_F1','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',ths,'<')
        ths=[-x for x in [0.005,0.01,0.015,0.02,0.025,0.03,0.04,0.05]]
        add('1000PEPEUSDT','PEPE_F1','pct_stretch',f'pct_stretch_{tf}_ema{ema}',tf,f'ema={ema}',ths,'<')

# ZRO_ZL2 long: returns 2d/3d/7d
for h in [1440,2880,4320,10080]:
    ths=[0.005,0.01,0.015,0.02,0.025,0.03,0.04,0.05,0.06,0.08,0.10]
    add('ZROUSDT','ZRO_ZL2','return',f'ret_{h}m','5m',f'h={h}',ths,'>')

# MNT_FL1 long & MNT_RB3 long: returns/runup high thresholds
for cfg in ['MNT_FL1','MNT_RB3']:
    for h in [240,720,1440,2880,4320,10080]:
        ths=[0.01,0.02,0.03,0.04,0.05,0.06,0.08,0.10,0.12,0.15,0.20]
        add('MNTUSDT',cfg,'return',f'ret_{h}m','5m',f'h={h}',ths,'>')
    for w in [720,1440,4320,10080]:
        ths=[0.02,0.03,0.04,0.05,0.06,0.08,0.10,0.12,0.15,0.20]
        add('MNTUSDT',cfg,'runup',f'runup_{w}m','5m',f'w={w}',ths,'>')

C=pd.DataFrame(CONDS); print('conditions',len(C),flush=True)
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
for sym in sorted(C.symbol.unique()):
    arrays,intdfs,_=tfa.build_symbol_data(sym,[])
    gap=np.flatnonzero(np.diff(np.asarray(arrays['ts']))>GAP*1000)
    sigz=np.load(HERE/f'{sym}_signals.npz')
    sf_all=pd.read_csv(HERE/f'{sym}_signal_features.csv')
    b=pd.read_csv(HERE/f'{sym}_baseline_trades.csv')
    for c in CONFIGS[sym]:
        cfg=c['name']; sub=C[(C.symbol==sym)&(C.config==cfg)]
        if sub.empty: continue
        sf=sf_all[sf_all['config']==cfg].set_index('ts')
        s_ts=sigz[f'{cfg}_ts']; s_dir=sigz[f'{cfg}_dir']; s_px=sigz[f'{cfg}_px']
        base=simulate_market(s_ts,s_dir,s_px,arrays,gap,fee=16.0,tp=float(c['tp']),sl=float(c['sl']),max_hold=172800)
        bm=metr(base); by=pd.to_datetime(base.entry_ts,unit='ms',utc=True).dt.year
        bynet={y:round(float(base.pnl_pct[by==y].sum()),2) for y in (2024,2025,2026)}
        bcfg=b[b.config==cfg].merge(sf,left_on='entry_ts',right_index=True,how='left')
        cache={}
        for r in sub.itertuples():
            feat=r.feature
            if feat not in cache: cache[feat]=sf.reindex(s_ts)[feat].to_numpy(float)
            vals=cache[feat]; th=float(r.threshold); op=r.op
            if op=='>': m=np.isfinite(vals)&(vals>th)
            else: m=np.isfinite(vals)&(vals<th)
            if not m.any():
                fm=bm; fynet=bynet
            else:
                t=simulate_market(s_ts[~m],s_dir[~m],s_px[~m],arrays,gap,fee=16.0,tp=float(c['tp']),sl=float(c['sl']),max_hold=172800)
                fm=metr(t); fy=pd.to_datetime(t.entry_ts,unit='ms',utc=True).dt.year
                fynet={y:round(float(t.pnl_pct[fy==y].sum()),2) for y in (2024,2025,2026)}
            ev=bcfg[feat].to_numpy(float)
            emask=(np.isfinite(ev)&(ev>th)) if op=='>' else (np.isfinite(ev)&(ev<th))
            ex=bcfg[emask]; kp=bcfg[~emask]; cp=ex.pnl_pct.to_numpy(float); kpp=kp.pnl_pct.to_numpy(float)
            p=stats.ttest_ind(cp,kpp,equal_var=False,alternative='less').pvalue if len(cp)>=2 and len(kpp)>=2 else np.nan
            rows.append(dict(symbol=sym,config=cfg,family=r.family,feature=feat,tf=r.tf,param=r.param,threshold=th,op=op,
                cut_n=int(emask.sum()),cut_tp=int((ex.exit_type=='tp').sum()),cut_net=round(float(cp.sum()),2) if len(cp) else 0.0,
                p_ttest=float(p) if np.isfinite(p) else np.nan,n=fm['n'],tp=fm['tp'],net=fm['net'],
                delta_net=round(fm['net']-bm['net'],2),delta_tp=fm['tp']-bm['tp'],dd=fm['dd'],max_losses=fm['max_losses'],
                delta_2024=round(fynet[2024]-bynet[2024],2),delta_2025=round(fynet[2025]-bynet[2025],2),delta_2026=round(fynet[2026]-bynet[2026],2)))
        print(sym,cfg,'rows',len(rows),round(time.time()-t0,1),flush=True)
    del arrays,intdfs,sigz,sf_all; gc.collect(); shutil.rmtree(tfa.TMP_ROOT/sym,ignore_errors=True)
df=pd.DataFrame(rows); df.to_csv(HERE/'refined_more.csv',index=False)
print('saved',df.shape,flush=True)
