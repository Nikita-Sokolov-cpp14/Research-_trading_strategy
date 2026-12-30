from __future__ import annotations
import gc, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'research/coverage'))
sys.path.insert(0,str(ROOT/'modeling/BTCUSDT')); sys.path.insert(0,str(ROOT/'modeling/trend_filter'))
from generate_portfolio import GAP, CONFIGS
from limit_model import simulate_market
import analyze_all as tfa
HERE=ROOT/'modeling/continuation_filter/out'
CONDS=[]
def add(sym,cfg,fam,feat,tf,param,ths,op):
    for th in ths:
        CONDS.append(dict(symbol=sym,config=cfg,family=fam,feature=feat,tf=tf,param=param,threshold=float(th),op=op))

# NEAR_NL1 short
for tf in ['1h','2h','4h','8h','1d']:
    for ema in [20,50]:
        add('NEARUSDT','NEAR_NL1','pct_stretch',f'pct_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.003,-0.005,-0.0075,-0.01,-0.0125,-0.015,-0.02,-0.03,-0.04,-0.05,-0.06,-0.08,-0.10],'<')
        add('NEARUSDT','NEAR_NL1','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.25,-0.5,-0.75,-1.0,-1.25,-1.5,-1.75,-2.0,-2.5,-3.0],'<')
for tf in ['2h','4h','8h']:
    for n in [20,50]:
        add('NEARUSDT','NEAR_NL1','boll_z',f'boll_z_{tf}_n{n}',tf,f'n={n}',
            [-0.25,-0.5,-0.75,-1.0,-1.25,-1.5,-2.0],'<')
for tf in ['1h','2h','4h','8h']:
    add('NEARUSDT','NEAR_NL1','rsi',f'rsi14_{tf}',tf,'rsi_th',[25,30,35,38,40,42,45],'<')

# BCH_FB1 short
for w in [60,240,720,1440]:
    add('BCHUSDT','BCH_FB1','drawdown',f'drawdown_{w}m','5m',f'w={w}',
        [-0.005,-0.0075,-0.01,-0.0125,-0.015,-0.0175,-0.02,-0.0225,-0.025,-0.03,-0.035,-0.04],'<')
for h in [240,720,1440,2880,4320]:
    add('BCHUSDT','BCH_FB1','return',f'ret_{h}m','5m',f'h={h}',
        [-0.005,-0.0075,-0.01,-0.0125,-0.015,-0.02,-0.025,-0.03,-0.04,-0.05],'<')
for tf in ['5m','15m','30m','1h','2h']:
    for ema in [20,50]:
        add('BCHUSDT','BCH_FB1','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.5,-0.75,-1.0,-1.25,-1.5,-1.75,-2.0,-2.5,-3.0,-4.0],'<')
        add('BCHUSDT','BCH_FB1','pct_stretch',f'pct_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.005,-0.0075,-0.01,-0.0125,-0.015,-0.02,-0.025,-0.03,-0.04],'<')
for tf in ['15m','30m','1h']:
    add('BCHUSDT','BCH_FB1','streak',f'streak_dn_{tf}',tf,'min_bars',[2,3,4,5],'>=')
    add('BCHUSDT','BCH_FB1','rsi',f'rsi14_{tf}',tf,'rsi_th',[25,30,35,40],'<')
for tf in ['15m','30m','1h','2h']:
    for n in [20,50]:
        add('BCHUSDT','BCH_FB1','boll_z',f'boll_z_{tf}_n{n}',tf,f'n={n}',[-0.5,-1.0,-1.5,-2.0,-2.5],'<')

# BTC_S1 short
for tf in ['5m','15m','30m','1h','2h','4h']:
    for ema in [20,50]:
        add('BTCUSDT','BTC_S1','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-1.0,-1.25,-1.5,-1.75,-2.0,-2.25,-2.5,-2.75,-3.0],'<')
for tf in ['5m','15m','30m','1h']:
    for ema in [20,50]:
        add('BTCUSDT','BTC_S1','pct_stretch',f'pct_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.003,-0.004,-0.005,-0.006,-0.0075,-0.009,-0.01,-0.0125,-0.015],'<')
for tf in ['15m','30m','1h']:
    add('BTCUSDT','BTC_S1','rsi',f'rsi14_{tf}',tf,'rsi_th',[28,30,32,34,35,36,38,40,42],'<')
for tf in ['15m','30m','1h','2h']:
    for n in [20,50]:
        add('BTCUSDT','BTC_S1','boll_z',f'boll_z_{tf}_n{n}',tf,f'n={n}',[-1.0,-1.5,-2.0,-2.5,-3.0],'<')

# XRP_XC4 short
for tf in ['2h','4h','8h','1d']:
    for ema in [20,50]:
        add('XRPUSDT','XRP_XC4','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.25,-0.5,-0.75,-1.0,-1.25,-1.5,-1.75,-2.0,-2.5,-3.0],'<')
        add('XRPUSDT','XRP_XC4','pct_stretch',f'pct_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.005,-0.0075,-0.01,-0.0125,-0.015,-0.02,-0.025,-0.03,-0.04,-0.05],'<')
for w in [720,1440,2880,4320,10080]:
    add('XRPUSDT','XRP_XC4','drawdown',f'drawdown_{w}m','5m',f'w={w}',
        [-0.01,-0.015,-0.02,-0.025,-0.03,-0.035,-0.04,-0.05,-0.06,-0.08],'<')
for tf in ['4h','8h','1d']:
    add('XRPUSDT','XRP_XC4','rsi',f'rsi14_{tf}',tf,'rsi_th',[25,30,35,38,40,42,45,50],'<')
for tf in ['4h','8h','1d']:
    for n in [20,50]:
        add('XRPUSDT','XRP_XC4','boll_z',f'boll_z_{tf}_n{n}',tf,f'n={n}',[-0.5,-0.75,-1.0,-1.25,-1.5,-2.0,-2.5],'<')
for h in [2880,4320,10080]:
    add('XRPUSDT','XRP_XC4','return',f'ret_{h}m','5m',f'h={h}',
        [-0.01,-0.02,-0.03,-0.04,-0.05,-0.06,-0.08,-0.10],'<')
for tf in ['5m','15m','30m','1h']:
    add('XRPUSDT','XRP_XC4','streak',f'streak_dn_{tf}',tf,'min_bars',[2,3,4,5,6],'>=')
for tf in ['5m','15m','30m','1h','2h','4h']:
    for ema in [20,50]:
        add('XRPUSDT','XRP_XC4','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.5,-0.75,-1.0,-1.25,-1.5,-2.0,-2.5],'<')

# JUP_RJ2 short
for tf in ['5m','15m','30m','1h']:
    add('JUPUSDT','JUP_RJ2','streak',f'streak_dn_{tf}',tf,'min_bars',[2,3,4,5,6,7,8],'>=')
for h in [720,1440,2880,4320,10080]:
    add('JUPUSDT','JUP_RJ2','return',f'ret_{h}m','5m',f'h={h}',
        [-0.005,-0.01,-0.015,-0.02,-0.03,-0.04,-0.05,-0.08],'<')
for tf in ['2h','4h','8h','1d']:
    for ema in [20,50]:
        add('JUPUSDT','JUP_RJ2','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.25,-0.5,-0.75,-1.0,-1.25,-1.5,-2.0,-2.5],'<')
        add('JUPUSDT','JUP_RJ2','pct_stretch',f'pct_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [-0.005,-0.01,-0.015,-0.02,-0.025,-0.03,-0.04,-0.05],'<')
for tf in ['15m','30m','1h','2h','4h']:
    for n in [20,50]:
        add('JUPUSDT','JUP_RJ2','boll_z',f'boll_z_{tf}_n{n}',tf,f'n={n}',[-0.5,-0.75,-1.0,-1.25,-1.5,-2.0,-2.5],'<')
for tf in ['2h','4h','8h','1d']:
    add('JUPUSDT','JUP_RJ2','rsi',f'rsi14_{tf}',tf,'rsi_th',[25,30,35,38,40],'<')

# DOGE_R1 long
for h in [60,120,240,480,720,1440,2880,4320,10080]:
    add('DOGEUSDT','DOGE_R1','return',f'ret_{h}m','5m',f'h={h}',
        [0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.12,0.15,0.18,0.20,0.25],'>')
for w in [60,240,720,1440,4320,10080]:
    add('DOGEUSDT','DOGE_R1','runup',f'runup_{w}m','5m',f'w={w}',
        [0.02,0.03,0.04,0.05,0.06,0.08,0.10,0.12,0.15,0.20,0.25],'>')
for tf in ['15m','30m','1h','2h','4h','8h','1d']:
    for ema in [20,50]:
        add('DOGEUSDT','DOGE_R1','pct_stretch',f'pct_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [0.005,0.0075,0.01,0.0125,0.015,0.02,0.025,0.03,0.04,0.05,0.06,0.08],'>')
        add('DOGEUSDT','DOGE_R1','atr_stretch',f'atr_stretch_{tf}_ema{ema}',tf,f'ema={ema}',
            [0.5,0.75,1.0,1.25,1.5,2.0,2.5,3.0,4.0],'>')
for tf in ['30m','1h','2h','4h','1d']:
    for n in [20,50]:
        add('DOGEUSDT','DOGE_R1','boll_z',f'boll_z_{tf}_n{n}',tf,f'n={n}',[0.5,0.75,1.0,1.25,1.5,2.0],'>')
for tf in ['1h','2h','4h','8h','1d']:
    add('DOGEUSDT','DOGE_R1','rsi',f'rsi14_{tf}',tf,'rsi_th',[55,60,65,70,75,80],'>')

C=pd.DataFrame(CONDS).drop_duplicates(['symbol','config','feature','threshold','op'])
print('conditions',len(C),flush=True)
def metr(t):
    if t.empty: return dict(n=0,tp=0,sl=0,timeout=0,net=0.0,dd=0.0,max_losses=0)
    x=t.sort_values('entry_ts'); p=x.pnl_pct.to_numpy(float)
    eq=np.r_[0.0,np.cumsum(x.sort_values('exit_ts').pnl_pct.to_numpy(float))]
    dd=float(np.max(np.maximum.accumulate(eq)-eq)); best=cur=0
    for v in p:
        if v<0: cur+=1; best=max(best,cur)
        else: cur=0
    return dict(n=len(x),tp=int((x.exit_type=='tp').sum()),sl=int((x.exit_type=='sl').sum()),
                timeout=int((x.exit_type=='timeout').sum()),net=round(float(p.sum()),2),
                dd=round(dd,2),max_losses=int(best))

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
            if feat not in sf.columns:
                continue
            if feat not in cache: cache[feat]=sf.reindex(s_ts)[feat].to_numpy(float)
            vals=cache[feat]; th=float(r.threshold); op=r.op
            if op=='>': m=np.isfinite(vals)&(vals>th)
            elif op=='<': m=np.isfinite(vals)&(vals<th)
            elif op=='>=': m=np.isfinite(vals)&(vals>=th)
            else: raise ValueError(op)
            if not m.any():
                fm=bm; fynet=bynet
            else:
                t=simulate_market(s_ts[~m],s_dir[~m],s_px[~m],arrays,gap,fee=16.0,tp=float(c['tp']),sl=float(c['sl']),max_hold=172800)
                fm=metr(t); fy=pd.to_datetime(t.entry_ts,unit='ms',utc=True).dt.year
                fynet={y:round(float(t.pnl_pct[fy==y].sum()),2) for y in (2024,2025,2026)}
            ev=bcfg[feat].to_numpy(float)
            if op=='>': emask=np.isfinite(ev)&(ev>th)
            elif op=='<': emask=np.isfinite(ev)&(ev<th)
            else: emask=np.isfinite(ev)&(ev>=th)
            ex=bcfg[emask]; kp=bcfg[~emask]
            cp=ex.pnl_pct.to_numpy(float); kpp=kp.pnl_pct.to_numpy(float)
            if len(cp)>=2 and len(kpp)>=2:
                p=stats.ttest_ind(cp,kpp,equal_var=False,alternative='less').pvalue
            else: p=np.nan
            rows.append(dict(symbol=sym,config=cfg,family=r.family,feature=feat,tf=r.tf,param=r.param,threshold=th,op=op,
                cut_n=int(emask.sum()),cut_tp=int((ex.exit_type=='tp').sum()),cut_net=round(float(cp.sum()),2) if len(cp) else 0.0,
                p_ttest=float(p) if np.isfinite(p) else np.nan,n=fm['n'],tp=fm['tp'],sl=fm['sl'],timeout=fm['timeout'],
                net=fm['net'],delta_net=round(fm['net']-bm['net'],2),delta_tp=fm['tp']-bm['tp'],dd=fm['dd'],max_losses=fm['max_losses'],
                delta_2024=round(fynet[2024]-bynet[2024],2),delta_2025=round(fynet[2025]-bynet[2025],2),delta_2026=round(fynet[2026]-bynet[2026],2)))
        print(sym,cfg,'conds',len(sub),'rows',len(rows),round(time.time()-t0,1),flush=True)
    del arrays,intdfs,sigz,sf_all; gc.collect(); shutil.rmtree(tfa.TMP_ROOT/sym,ignore_errors=True)
df=pd.DataFrame(rows); df.to_csv(HERE/'refined_selected_causal.csv',index=False)
print('saved',df.shape,flush=True)
