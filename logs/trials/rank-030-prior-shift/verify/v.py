import sys,os,hashlib
sys.path.insert(0,'src')
import numpy as np, pandas as pd
from scipy.optimize import minimize
import evalkit as ek, stacker, oppid
D=oppid.DATA
def lsm(x): return x-np.logaddexp.reduce(x,-1,keepdims=True)
def ld(name):
    if name=='dev':
        d=ek.make_draws('dev',R=200); s=np.load(os.path.join(stacker.STACK,'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:8]
        a=np.load(D+'/oppid/xdev/LL_dev_e2dp.npz')['LLa'][:8]
    elif name=='calib':
        d=stacker.calib_draws(R=200,seed=0); s=np.load(D+'/oppid/stack_dev2calib.npz')['logp'][:8]; a=np.load(D+'/oppid/val/LL_calib_e2dp.npz')['LLa'][:8]
    else:
        d=ek.make_draws('holdout',R=200); s=np.load(D+'/oppid/stack_holdout_l1.npz')['logp'][:8]; a=np.load(D+'/oppid/xho/LL_holdout_e2dp.npz')['LLa'][:8]
    return dict(s=lsm(s.astype(float)),a=a.astype(float),lab=d['label'][:8],n=d['n'][:8],d=d)
def cef(p,sets):
    t=0
    for x in sets:
        z=lsm(p[0]*x['s']+p[1]*x['a']); t+=-np.take_along_axis(z,x['lab'][...,None],-1).mean()
    return t/len(sets)
def fit(sets):
    return minimize(cef,[1,1],args=(sets,),method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-10)).x
SZ=(5,10,15,20); LAMS=np.round(np.arange(0,2.01,.25),2)
def v1(excl=None):
    g,_=oppid.load_train(); sp=oppid.split_players()
    g=g[g.hd<=1].copy(); 
    if excl: g=g[g.player_id.map(sp).fillna('x')!=excl]
    c=g.groupby(['player_id','color']).size().unstack(fill_value=0)
    lev=g.groupby('player_id')['y'].first().reindex(c.index).to_numpy(); mx=c.max(1).to_numpy()
    tot=np.bincount(lev,minlength=10)
    out={k:np.bincount(lev[mx>=k],minlength=10)/ (mx>=k).sum() for k in SZ}
    return out,tot
def pri(V,lam,k):
    p=V[k]**lam; return p/p.sum()
def conf(sets,w):
    o={}
    for k in SZ:
        C=np.full((10,10),.25)
        for x in sets:
            an=ek.decode_expscore(w[0]*x['s']+w[1]*x['a']); m=x['n']==k
            for i,j in zip(an[m],x['lab'][m]): C[i,j]+=1
        o[k]=C/C.sum(0,keepdims=True)
    return o
def prof(z,n,C,V):
    an=ek.decode_expscore(z); ll=[]
    for lam in LAMS:
        t=0
        for k in SZ:
            cnt=np.bincount(an[n==k],minlength=10); t+=cnt@np.log(C[k]@pri(V,lam,k))
        ll.append(t)
    ll=np.array(ll); return ll-ll[0]
def lh(z,n,C,V):
    p=prof(z,n,C,V); return LAMS[p.argmax()] if p.max()>=1.92 else 0.0
def ans(z,n,V,lam):
    adj=np.zeros_like(z)
    for k in SZ: adj[n==k]=np.log(pri(V,lam,k)*10)
    return ek.decode_expscore(z+adj)
def sc(a,lab): return np.mean([ek.per_question_score(a[r],lab[r]).mean() for r in range(len(lab))])
C_,D_,H_=ld('calib'),ld('dev'),ld('holdout')
W={}
for t,s in (('calib',[C_]),('dev',[D_]),('calib+dev',[C_,D_])):
    W[t]=fit(s); print('V1 w',t,W[t])
def read(x,w,C,V):
    z1=x['s']+x['a']; zw=w[0]*x['s']+w[1]*x['a']
    ls=[lh(zw[r],x['n'][r],C,V) for r in range(8)]
    return sc(ek.decode_expscore(z1),x['lab']),sc(ek.decode_expscore(zw),x['lab']),sc(np.stack([ans(zw[r],x['n'][r],V,ls[r]) for r in range(8)]),x['lab']),ls
V,_=v1('dev'); print('V2',read(D_,W['calib'],conf([C_],W['calib']),V))
V,_=v1('holdout'); print('V3',read(H_,W['calib+dev'],conf([C_,D_],W['calib+dev']),V))
# V1 table print
Va,tot=v1(None); print('V7 totals',tot)
for k in SZ: print(k,np.round(Va[k]*200,1))
Vd,_=v1('dev'); print('dev-excl',np.round(Vd[5]*200,1))
# V7 balance
for nm,x in (('dev',D_),('holdout',H_),('calib',C_)):
    print(nm,'bal',all((np.bincount(x['lab'][r],minlength=10)==np.bincount(x['lab'][r],minlength=10)[0]).all() for r in range(8)))
# test
st=np.load(os.path.join(stacker.STACK,'test_qlogp_l1_ord_tau_full_20261110.npz')); ll=np.load(D+'/oppid/all/LL_test_e2dp.npz')
qid=st['qid']; ix=pd.Index(ll['qid']).get_indexer(qid)
tg=pd.read_csv(D+'/test_games.csv',usecols=['question_id','num_games']).drop_duplicates('question_id').set_index('question_id')
n=tg['num_games'].reindex(qid).to_numpy(); s=lsm(st['logp'].astype(float)); a=ll['LLa'][ix].astype(float)
w=W['calib+dev']; C=conf([C_,D_],w); V=Va
zw=w[0]*s+w[1]*a; p=prof(zw,n,C,V); lam=lh(zw,n,C,V); print('V6',lam,np.round(p,2))
pub=np.array([q.startswith('pub') for q in qid])
for m in (pub,~pub): print(np.round(prof(zw[m],n[m],C,V),2))
sample=pd.read_csv('tutorial/tests/sample_submission_rank.csv'); old=pd.read_csv('logs/submissions/2026-11-15_0747_rank_loo-e2dp.csv').set_index('question_id')['pred_rank']
oldv=old.reindex(sample.question_id).values; L=np.array(ek.LEVELS)
cd='logs/trials/rank-030-prior-shift/candidates/'
for f,an in (('candidate_20261119_c6_weights_prior.csv',ans(zw,n,V,lam)),('candidate_20261119_c6w_weights_only.csv',ek.decode_expscore(zw))):
    df=pd.read_csv(cd+f); mine=pd.Series(L[an],index=qid).reindex(sample.question_id).values
    print(f,len(df),list(df.columns),(df.question_id==sample.question_id).all(),df.pred_rank.isin(L).all(),(df.pred_rank.values==mine).sum(),hashlib.sha256(open(cd+f,'rb').read()).hexdigest()[:16])
    d=df.pred_rank.values!=oldv; pb=sample.question_id.str.startswith('pub').values; print(' diff pub',(d&pb).sum(),'priv',(d&~pb).sum())
