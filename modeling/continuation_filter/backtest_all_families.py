#!/usr/bin/env python3
"""Full family-grid proper backtests for all 19 configs (7 measures)."""
from __future__ import annotations

import gc, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'research/coverage'))
sys.path.insert(0, str(ROOT/'modeling/BTCUSDT')); sys.path.insert(0, str(ROOT/'modeling/trend_filter'))
from generate_portfolio import GAP, CONFIGS  # noqa
from limit_model import simulate_market  # noqa
import analyze_all as tfa  # noqa

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
EV = pd.read_csv(HERE / 'events_continuation.csv')

def metrics(t):
    if t.empty: return dict(n=0, tp=0, sl=0, timeout=0, win=0, net=0.0, dd=0.0, max_losses=0)
    x = t.sort_values('entry_ts'); p = x.pnl_pct.to_numpy(float)
    eq = np.r_[0.0, np.cumsum(x.sort_values('exit_ts').pnl_pct.to_numpy(float))]
    dd = float(np.max(np.maximum.accumulate(eq) - eq)); best = cur = 0
    for v in p:
        if v < 0: cur += 1; best = max(best, cur)
        else: cur = 0
    return dict(n=len(x), tp=int((x.exit_type=='tp').sum()), sl=int((x.exit_type=='sl').sum()),
                timeout=int((x.exit_type=='timeout').sum()), win=int((p>0).sum()),
                net=round(float(p.sum()),2), dd=round(dd,2), max_losses=int(best))

def main():
    rows=[]; t0=time.time()
    for sym in sorted(CONFIGS):
        arrays,intdfs,_=tfa.build_symbol_data(sym,[])
        gap=np.flatnonzero(np.diff(np.asarray(arrays['ts']))>GAP*1000)
        sigz=np.load(OUT/f'{sym}_signals.npz')
        sf_all=pd.read_csv(OUT/f'{sym}_signal_features.csv')
        for c in CONFIGS[sym]:
            cfg=c['name']; sub=EV[(EV.symbol==sym)&(EV.config==cfg)&(EV.cut_n>0)]
            sf=sf_all[sf_all['config']==cfg].set_index('ts')
            s_ts=sigz[f'{cfg}_ts']; s_dir=sigz[f'{cfg}_dir']; s_px=sigz[f'{cfg}_px']
            base=simulate_market(s_ts,s_dir,s_px,arrays,gap,fee=16.0,tp=float(c['tp']),sl=float(c['sl']),max_hold=172800)
            bm=metrics(base)
            by=pd.to_datetime(base.entry_ts,unit='ms',utc=True).dt.year
            bynet={y:round(float(base.pnl_pct[by==y].sum()),2) for y in (2024,2025,2026)}
            rows.append(dict(symbol=sym,config=cfg,family='baseline',feature='',tf='',param='',threshold=np.nan,op='',
                             **bm,delta_net=0.0,delta_tp=0,base_net=bm['net'],base_dd=bm['dd'],base_maxL=bm['max_losses'],
                             **{f'delta_{y}':0.0 for y in (2024,2025,2026)}))
            cache={}
            for ev in sub.itertuples():
                feat=ev.feature
                if feat not in cache: cache[feat]=sf.reindex(s_ts)[feat].to_numpy(float)
                vals=cache[feat]; th=float(ev.threshold); op=ev.op
                if op=='>': m=np.isfinite(vals)&(vals>th)
                elif op=='<': m=np.isfinite(vals)&(vals<th)
                elif op=='>=': m=np.isfinite(vals)&(vals>=th)
                else: raise ValueError(op)
                keep=~m
                # if nothing removed skip simulation
                if not m.any():
                    fm=bm; fynet=bynet
                else:
                    t=simulate_market(s_ts[keep],s_dir[keep],s_px[keep],arrays,gap,fee=16.0,
                                      tp=float(c['tp']),sl=float(c['sl']),max_hold=172800)
                    fm=metrics(t); fy=pd.to_datetime(t.entry_ts,unit='ms',utc=True).dt.year
                    fynet={y:round(float(t.pnl_pct[fy==y].sum()),2) for y in (2024,2025,2026)}
                rows.append(dict(symbol=sym,config=cfg,family=ev.family,feature=feat,tf=ev.tf,param=ev.param,
                                 threshold=th,op=op,**fm,delta_net=round(fm['net']-bm['net'],2),
                                 delta_tp=fm['tp']-bm['tp'],base_net=bm['net'],base_dd=bm['dd'],
                                 base_maxL=bm['max_losses'],
                                 **{f'delta_{y}':round(fynet[y]-bynet[y],2) for y in (2024,2025,2026)}))
            print(sym,cfg,'baseline_n',bm['n'],'conds',len(sub),'rows',len(rows),'t',round(time.time()-t0,1),flush=True)
        del arrays,intdfs,sigz,sf; gc.collect(); shutil.rmtree(tfa.TMP_ROOT/sym,ignore_errors=True)
    df=pd.DataFrame(rows); df.to_csv(HERE/'backtests_all_families.csv',index=False)
    print('saved',df.shape,'in',round(time.time()-t0,1),flush=True)

if __name__=='__main__': main()
