import sys; sys.path.insert(0,'src')
import numpy as np, evalkit as ek
from scipy.optimize import linprog
E=np.exp(-1)
def sc(p,t):
    d=abs(p-t); return 1.0 if d==0 else (E if d==1 else 0.0)
def myE(lp):
    p=np.exp(lp-lp.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); n=len(p); M=np.zeros((n,10))
    for c in range(10):
        for t in range(10):
            M[:,c]+=p[:,t]*sc(c,t)
    return M
def lp_obj(M,per):
    n=len(M); # x[q,c]
    c=-M.ravel(); Aeq=[];beq=[]
    for q in range(n):
        r=np.zeros((n,10)); r[q,:]=1; Aeq.append(r.ravel()); beq.append(1)
    for k in range(10):
        r=np.zeros((n,10)); r[:,k]=1; Aeq.append(r.ravel()); beq.append(per)
    s=linprog(c,A_eq=np.array(Aeq),b_eq=beq,bounds=(0,1),method='highs'); return -s.fun
rng=np.random.default_rng(5); mx=0; mxb=0
for i in range(24):
    n=int(rng.choice([20,30,50,100]))
    kind=i%4
    if kind==0: lp=rng.normal(size=(n,10))
    elif kind==1: lp=rng.normal(size=(n,10))*8
    elif kind==2: lp=np.round(rng.normal(size=(n,10))*2)/2   # ties
    else: lp=np.zeros((n,10)); lp[:, :]=np.log(np.full(10,.1)); lp[:5]=rng.normal(size=(5,10))  # uniform rows
    lp=lp-np.logaddexp.reduce(lp,1,keepdims=True)
    M=myE(lp); e=ek.expected_score_matrix(lp); mx=max(mx,abs(M-e).max())
    assert (ek.decode_expscore(lp)==e.argmax(1)).all()
    # expscore argmax: value of chosen under my matrix equals my max
    assert np.allclose(M[np.arange(n),ek.decode_expscore(lp)],M.max(1),atol=1e-9)
    assert (ek.decode_argmax(lp)==lp.argmax(1)).all()
    pr=ek.decode_balanced(lp); assert (np.bincount(pr,minlength=10)==n//10).all()
    obj=M[np.arange(n),pr].sum(); ref=lp_obj(M,n//10); mxb=max(mxb,abs(obj-ref))
for a,b in [(0,0),(0,1),(0,2),(3,4),(9,7),(5,5)]:
    assert abs(ek.per_question_score(np.array([a]),np.array([b]))[0]-sc(a,b))<1e-15
print('C5 max |E diff|',mx,'max balanced obj diff vs LP',mxb)
# balanced ties: uniform logp, sorted-by-level labels
n=400; lab=np.repeat(np.arange(10),40); lp=np.full((n,10),-np.log(10.))
pr=ek.decode_balanced(lp); print('uniform raw decode_balanced on sorted labels score (ties argmin order, expect maybe inflated):',ek.score(pr,lab))
d=ek.make_draws('dev')
# C7 / C8 pieces
import pandas as pd
pools=ek.pools(); dv=pools[pools.split=='dev']
gids=np.unique(np.concatenate([[int(x) for x in s.split(';')] for s in dv.full])); print('dev full gids',len(gids))
gt=ek.games_table().set_index('gid'); gl=pd.Series(gt.loc[gids,'level']).map({l:i for i,l in enumerate(ek.LEVELS)}).to_numpy()
uni=np.full((len(gids),10),-np.log(10),np.float32)
dfull=ek.make_draws('dev',pool='full')
r=ek.evaluate_games({'gid':gids,'logp':uni},'dev',dfull,boot=5)
print('uniform full-pool balanced/exp/argmax',r['balanced']['mean'],r['expscore']['mean'],r['argmax']['mean'])
rng=np.random.default_rng(3); oh=np.full((len(gids),10),-6.0); 
# noisy one-hot
lg=rng.normal(size=(len(gids),10))*1.0; lg[np.arange(len(gids)),gl]+=1.0
lp=(lg-np.logaddexp.reduce(lg,1,keepdims=True)).astype(np.float32)
res=ek.evaluate_games({'gid':gids,'logp':lp},'dev',dfull,boot=5)
# own pipeline
lp64=lp.astype(np.float64); idx={int(g):i for i,g in enumerate(gids)}
R,Q=dfull['label'].shape; tot={'balanced':[], 'expscore':[], 'argmax':[]}
from scipy.optimize import linear_sum_assignment
for rr in range(R):
    g0,g1=dfull['goff'][rr],dfull['goff'][rr+1]; fl=dfull['gids'][g0:g1]; ns=dfull['n'][rr]; off=np.r_[0,np.cumsum(ns)]
    ql=np.array([lp64[[idx[int(x)] for x in fl[off[i]:off[i+1]]]].mean(0) for i in range(Q)])
    ql=ql-np.logaddexp.reduce(ql,1,keepdims=True); lab=dfull['label'][rr]
    M=myE(ql)
    perm=np.random.default_rng(1000+rr).permutation(Q)
    pb=np.empty(Q,int); r_,c_=linear_sum_assignment(-M[perm][:,np.repeat(np.arange(10),Q//10)]); pb[perm[r_]]=np.repeat(np.arange(10),Q//10)[c_]
    for nm,pp in (('balanced',pb),('expscore',M.argmax(1)),('argmax',ql.argmax(1))):
        tot[nm].append(np.mean([sc(a,b) for a,b in zip(pp,lab)]))
for nm in tot: print(nm,'evalkit',res[nm]['mean'],'mine',np.mean(tot[nm]),'diff',abs(res[nm]['mean']-np.mean(tot[nm])))
# label check: draws labels equal true level of games
bad=0
for rr in (0,5,77):
    for lb,gq in zip(dfull['label'][rr],ek.draw_questions(dfull,rr)):
        if (gl[np.searchsorted(gids,gq)]!=lb).any(): bad+=1
print('label mismatches',bad)
# missing gid
try:
    ek.evaluate_games({'gid':gids[1:],'logp':lp[1:]},'dev',dfull,boot=5); print('MISSING NOT RAISED')
except KeyError as e: print('missing raises KeyError ok')
# sorted-order tie check with core-draw uniform
dc=ek.make_draws('dev'); 
g2=np.unique(dc['gids']); u2=np.full((len(g2),10),-np.log(10),np.float32)
print('uniform core balanced',ek.evaluate_games({'gid':g2,'logp':u2},'dev',dc,boot=5)['balanced']['mean'])
# C8
tg=ek.train_gids(); print('train_gids',len(tg))
pm=ek.players().set_index('player_id').split
g=ek.games_table(); print('train_gids players splits',g.set_index('gid').loc[tg,'player_id'].map(pm).value_counts().to_dict())
tgall=ek.train_gids(False); print('with dropped',len(tgall),'expected games of train_v2',(g.player_id.map(pm)=='train_v2').sum())
hp=ek.pools(); hp=hp[hp.split=='holdout']; hg=int(hp.full.iloc[0].split(';')[0]); dp=dv.player_id.iloc[0]; dg=int(dv.full.iloc[0].split(';')[0])
for nm,ids,kw in [('dev player',list(ek.train_players()[:5])+[dp],{}),('holdout gid',np.r_[tg[:10],hg],{}),('holdout gid allow_dev',np.r_[tg[:10],hg],{'allow_dev':True}),('dev gid',np.r_[tg[:10],dg],{}),('holdout pid',[hp.player_id.iloc[0]],{'allow_dev':True})]:
    try: ek.assert_no_leak(ids,'dev',**kw); print(nm,'NOT RAISED')
    except AssertionError as e: print(nm,'raises:',str(e)[:60])
print('clean ok',ek.assert_no_leak(tg,'dev'))
# dev gids with allow_dev and no eval_ids scoring dev
try: ek.assert_no_leak(np.r_[tg[:10],dg],'dev',allow_dev=True); print('allow_dev w/o eval_ids NOT RAISED')
except AssertionError as e: print('allow_dev needs eval_ids ok')
try: ek.assert_no_leak(np.r_[tg[:10],dg],'dev',allow_dev=True,eval_ids=[dp]); print('overlap eval_ids: NOT RAISED (dg belongs to dp? ',dp,')')
except AssertionError as e: print('overlap raises ok')
dh=ek.make_draws('holdout')
for f in (lambda: ek.evaluate_games({'gid':g2,'logp':u2},'holdout',dh), lambda: ek.evaluate_questions(np.zeros((200,400,10)),'holdout',dh)):
    try: f(); print('HOLDOUT NOT REFUSED')
    except PermissionError: print('holdout refused')
