import numpy as np, pandas as pd, glob, os
L=['D','C','B','A','1D','2D','3D','4D','5D','6D']
pools=pd.read_csv('data/pools_v2.csv',dtype={'player_id':str}).set_index('player_id')
G=pd.read_csv('data/train_games.csv',usecols=['gid','player_id','color'],dtype={'player_id':str}); GP=G.player_id.values; GC=G.color.values
POOL={p:(r.split,r.level,r.colour,set(map(int,r.core.split(';'))),set(map(int,r.full.split(';')))) for p,r in pools.iterrows()}
tg=pd.read_csv('data/test_games.csv',usecols=['question_id','num_games','color'])
tq=tg.groupby('question_id').agg(n=('num_games','first'),nc=('color','nunique'))
print('test questions',len(tq),'multi-colour questions',(tq.nc>1).sum())
tc=np.bincount(tq.n,minlength=21)[5:]/len(tq)
allN=[]
for f in sorted(glob.glob('data/draws_holdout_*.npz'))[2:]:
    z=dict(np.load(f)); R,Q=z['label'].shape; sp=str(z['meta'][0]); pool=str(z['meta'][1]); fx=int(z['meta'][4])
    ok=True
    for r in (list(range(0,R,25))+[R-1]):
        pid=z['pid'][r]; lab=z['label'][r]; ok&=len(set(pid))==Q and (np.bincount(lab,minlength=10)==40).all()
        g0,g1=z['goff'][r],z['goff'][r+1]; fl=np.split(z['gids'][g0:g1],np.cumsum(z['n'][r])[:-1])
        for p,lb,gg in zip(pid,lab,fl):
            P=POOL[p]; ok&=P[0]==sp and L[lb]==P[1] and len(set(gg))==len(gg)
            ok&=set(map(int,gg))<=P[3 if pool=='core' else 4] and (GP[gg]==p).all() and (GC[gg]==P[2]).all()
            if fx>0: ok&= len(gg)==min(fx,len(P[3 if pool=='core' else 4]))
    n=z['n']; 
    # full-draw consistency for every draw: distinct players & counts
    allok=all(len(set(z['pid'][r]))==Q and (np.bincount(z['label'][r],minlength=10)==40).all() for r in range(R))
    print(os.path.basename(f),'R',R,'Q',Q,'sampled-check',ok,'all draws distinct/40perlevel',allok,'n range',n.min(),n.max(),'mean',round(n.mean(),2))
    if fx<0 and pool=='core' and sp=='dev':
        allN.append(n.ravel())
for nm,pool,sp in []: pass
# histogram for unfixed draws
for f in sorted(glob.glob('data/draws_*_200_0.npz')):
    z=dict(np.load(f)); n=z['n']
    # unclipped by pool size: compare with test; pool shortfall explains deficit
    h=np.bincount(n.ravel(),minlength=21)[5:]/n.size
    print(os.path.basename(f),'TV dist to test',round(0.5*np.abs(h-tc).sum(),4),'mean',round(n.mean(),3),'test mean',round(tq.n.mean(),3))
print('test hist',np.round(tc,3))
# draw0 == rank-008
z=dict(np.load('data/draws_dev_core_200_0.npz')); r8=np.load('logs/trials/rank-008-humansl-pilot/cnn_pl40.npz')
print('rank008 keys',r8.files)
h=pd.read_csv('logs/trials/rank-007-heldout-questions/heldout_questions.csv',dtype={'player_id':str})
exp=h.sort_values(['label','order']).groupby('level',sort=False).head(40)
exp=exp[exp.level.isin(L)]
exp=pd.concat([h[h.level==l].sort_values('order').head(40) for l in L])
gm=pd.read_csv('data/train_games.csv',usecols=['gid','level','row'])
key={(l,r):i for i,l,r in zip(gm.gid,gm.level,gm.row)}
print('draw0 pids == first40/level by order',list(exp.player_id)==list(z['pid'][0]))
eg=[key[(q.level,int(s.split(':')[1]))] for q in exp.itertuples() for s in q.games.split(';')]
print('draw0 gids equal (ordered)',eg==list(z['gids'][:z['goff'][1]]),'n equal',list(exp.n_games)==list(z['n'][0]))
print('draw0 set-equal per question',all(set(a)==set(b) for a,b in zip([[key[(q.level,int(s.split(':')[1]))] for s in q.games.split(';')] for q in exp.itertuples()],np.split(z['gids'][:z['goff'][1]],np.cumsum(z['n'][0])[:-1]))))
if 'qids' in r8.files:
    print('rank008 qids == exp question_ids',list(r8['qids'])==list(exp.question_id), 'gq sum',len(r8['gq']))
z2=dict(np.load('data/draws_dev_full_200_0.npz')); print('dev full draw0 pids same',list(z2['pid'][0])==list(z['pid'][0]), 'gids same',np.array_equal(z2['gids'][:z2['goff'][1]],z['gids'][:z['goff'][1]]))
# draws independence: draw1 differs
print('draw1 pid != draw0',not np.array_equal(z['pid'][1],z['pid'][0]))
