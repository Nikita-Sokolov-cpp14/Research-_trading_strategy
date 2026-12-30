from __future__ import annotations
import sys, gc, shutil, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'research/coverage'))
sys.path.insert(0,str(ROOT/'modeling/BTCUSDT')); sys.path.insert(0,str(ROOT/'modeling/trend_filter')); sys.path.insert(0,str(ROOT/'modeling/continuation_filter'))
from generate_portfolio import GAP, CONFIGS, compute_pfd_components, compute_regime_features, compute_signals_from_components, mask_ts, regime_intervals
from limit_model import simulate_market, simulate_limit
import analyze_all as tfa
import prepare as prep

FILTER_SECTIONS={('BTCUSDT','BTC_F1t3'):'PFD_F1T3_FLAT',('DOGEUSDT','DOGE_S1'):'PFD_S1_TP8',('JUPUSDT','JUP_SC2'):'PFD_SC2_SHORT',('MNTUSDT','MNT_FL1'):'PFD_FL1_FLAT',('XRPUSDT','XRP_XC4'):'PFD_XC4_LONG'}
extra=prep.read_extra_filters()
ticks=__import__('json').loads((ROOT/'modeling/all_pairs/ticks.json').read_text())
def tick(sym):
    rec=ticks[sym]
    for cat in ('linear','spot'):
        if cat in rec and rec[cat].get('tickSize'): return float(rec[cat]['tickSize'])
    raise KeyError(sym)
def metrics(t):
    if t.empty: return dict(n=0,tp=0,sl=0,timeout=0,net=0.0,dd=0.0,max_losses=0)
    x=t.sort_values('entry_ts'); p=x.pnl_pct.to_numpy(float)
    eq=np.r_[0.0,np.cumsum(x.sort_values('exit_ts').pnl_pct.to_numpy(float))]
    dd=float(np.max(np.maximum.accumulate(eq)-eq)); best=cur=0
    for v in p:
        if v<0: cur+=1; best=max(best,cur)
        else: cur=0
    return dict(n=len(x),tp=int((x.exit_type=='tp').sum()),sl=int((x.exit_type=='sl').sum()),
                timeout=int((x.exit_type=='timeout').sum()),net=round(float(p.sum()),2),dd=round(dd,2),max_losses=int(best))
def old_map(ts_arr,keys,vals,tf_ms):
    q=((ts_arr-1)//tf_ms)*tf_ms
    idx=np.searchsorted(keys,q,side='left')
    ok=(idx<len(keys))&(keys[np.clip(idx,0,len(keys)-1)]==q)
    out=np.full(len(ts_arr),np.nan); out[ok]=vals[idx[ok]]; return out

rows=[]
for sym in sorted({s for s,c in extra}):
    intervals=sorted({int(c['interval']) for c in CONFIGS[sym]})
    arrays,intdfs,_=tfa.build_symbol_data(sym,intervals)
    gap=np.flatnonzero(np.diff(np.asarray(arrays['ts']))>GAP*1000)
    bars5=prep.build_5m_ohlc(arrays)
    feats=prep.build_feature_tables(bars5)
    comps,regs={},{}
    for c in CONFIGS[sym]:
        cfg=c['name']
        if (sym,cfg) not in extra: continue
        f=extra[(sym,cfg)]
        interval=int(c['interval']); interval_ms=interval*1000
        dint=intdfs[interval]; ts=dint['close_last_ts'].to_numpy(np.int64); px=dint['close_last'].to_numpy(float)
        key=(interval,int(c['w']))
        if key not in comps:
            comps[key]=compute_pfd_components(dint,int(c['w']),'vwap',max_gap_sec=GAP)
            regs[key]=compute_regime_features(dint,comps[key],price_source='vwap',autocorr_window=0,vol_window=0,max_gap_sec=GAP)
        comp,reg=comps[key],regs[key]
        sig=compute_signals_from_components(dint,comp,float(c['sigma']),signal_mode=c['mode'],
            confirm_intervals=int(c['conf']),trend_ema_span=0,trend_filter_mode='aligned',direction=c['direction'],
            pz_weight=float(c['pz']),intz_weight=float(c['intz']),trend_prices=dint['vwap_last'].to_numpy(float),
            trend_strength_min=0.0,autocorr_window=0,autocorr_mode='follow',autocorr_threshold=0.0,
            autocorr=reg.get('autocorr'),vol_window=0,vol_ratio_min=0.0,vol_ratio_max=1e9,
            vol_ratio=reg.get('vol_ratio'),vol24_max=0.0,vol1h_max=0.0,volspike_max=0.0,
            vol24=reg.get('vol24'),vol1h=reg.get('vol1h'),volspike=reg.get('volspike'))
        # builtin rsi filter (causal D-based) for consistency
        rsi_filter=c.get('rsi')
        if isinstance(rsi_filter,str) and rsi_filter:
            minutes=15 if c['rsi_tf']=='15m' else 5
            label=f'{minutes}m'
            rv=prep.map_feature(ts,*feats[f'rsi14_{label}'],minutes*60000,interval_ms)
            msk=np.isfinite(rv)&((rv>50) if rsi_filter=='>' else (rv<50))
            sig=np.where(msk,sig,0)
        sig=np.where(mask_ts(ts,regime_intervals(sym,c['regime'])),sig,0)
        label={1800000:'30m',3600000:'1h',14400000:'4h',28800000:'8h',86400000:'1d'}[f['timeframe_ms']]
        vals=feats[f'rsi14_{label}']
        oldv=old_map(ts,*vals,f['timeframe_ms'])
        newv=prep.map_feature(ts,*vals,f['timeframe_ms'],interval_ms)
        def block(v):
            return (np.isfinite(v)&(v<f['threshold'])) if f['comparison']=='<' else (np.isfinite(v)&(v>f['threshold']))
        variants={'no_extra':sig,'old_extra':np.where(block(oldv),0,sig),'causal_extra':np.where(block(newv),0,sig)}
        for name,s in variants.items():
            nz=s!=0; s_ts,s_dir,s_px=ts[nz],s[nz].astype(np.int8),px[nz]
            base_m=simulate_market(s_ts,s_dir,s_px,arrays,gap,fee=16.0,tp=float(c['tp']),sl=float(c['sl']),max_hold=172800)
            mm=metrics(base_m)
            row=dict(symbol=sym,config=cfg,variant=name,signals=len(s_ts),**mm)
            # limit for BTC_F1t3 only
            if cfg=='BTC_F1t3':
                lm=metrics(simulate_limit(s_ts,s_dir,s_px,arrays,gap,T=5,N=5,tick=tick(sym),fee_market=16.0,fee_limit=6.4,tp=float(c['tp']),sl=float(c['sl']),max_hold=172800))
                row.update({f'limit_{k}':v for k,v in lm.items()})
            rows.append(row)
        print(sym,cfg,'done',flush=True)
    del arrays,intdfs,bars5,feats,comps,regs; gc.collect(); shutil.rmtree(tfa.TMP_ROOT/sym,ignore_errors=True)
df=pd.DataFrame(rows); df.to_csv(ROOT/'modeling/continuation_filter/out/extra_rsi_causal_audit.csv',index=False)
print(df.to_string(index=False))
