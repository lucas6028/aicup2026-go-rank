import numpy as np, pandas as pd, hashlib
L=['D','C','B','A','1D','2D','3D','4D','5D','6D']
pl=pd.read_csv('data/players.csv',dtype=str); p2=pd.read_csv('data/players_v2.csv',dtype=str)
h=pd.read_csv('logs/trials/rank-007-heldout-questions/heldout_questions.csv',dtype={'player_id':str})
g=pd.read_csv('data/train_games.csv',dtype={'player_id':str})
print('rows',len(p2),'unique',p2.player_id.is_unique, 'same ids as players', set(p2.player_id)==set(pl.player_id))
print(p2.split.value_counts().to_dict())
m=p2.merge(pl[['player_id','split','level','n_games']],on='player_id',suffixes=('','_o'))
print('dev==val', set(m[m.split=='dev'].player_id)==set(m[m.split_o=='val'].player_id), 'level/n_games preserved',(m.level==m.level_o).all(),(m.n_games==m.n_games_o).all())
print('h order unique per level', all(h[h.level==l].order.is_unique for l in L), 'h player unique', h.player_id.is_unique)
exp={}
ok=True
for l in L:
    k=((pl.split=='val')&(pl.level==l)).sum()
    q=h[h.level==l].sort_values('order')
    # order assumed 0..n; check by value
    dev=set(q[(q.order>=0)&(q.order<k)].player_id); ho=set(q[(q.order>=k)&(q.order<k+50)].player_id)
    got_dev=set(p2[(p2.level==l)&(p2.split=='dev')].player_id); got_ho=set(p2[(p2.level==l)&(p2.split=='holdout')].player_id)
    ok&= dev==got_dev and ho==got_ho and len(ho)==50
    print(l,'k',k,len(got_ho),dev==got_dev,ho==got_ho)
    # levels of those players agree
    ok&= (p2[p2.player_id.isin(ho)].level==l).all()
print('C1 per-level OK',ok)
# train_v2 = rest
rest=set(p2.player_id)-set(p2[p2.split!='train_v2'].player_id)
print('train_v2 count',len(rest),(p2.split=='train_v2').sum())
# C2
mv=np.load('data/train_moves.npy',mmap_mode='r')
hh=np.array([hashlib.sha1(mv[s:s+n].tobytes()).hexdigest() for s,n in zip(g.start,g.n_moves)])
g['hh']=hh; g=g.merge(p2[['player_id','split']].rename(columns={'split':'sp'}),on='player_id')
print('games',len(g),'all players in v2',g.sp.notna().all())
S={k:set(g[g.sp==k].hh) for k in ['train_v2','dev','holdout']}
print('train∩dev',len(S['train_v2']&S['dev']),'train∩hold',len(S['train_v2']&S['holdout']),'dev∩hold',len(S['dev']&S['holdout']))
print('player in >1 level',(g.groupby('player_id')['level'].nunique()>1).sum())
# also move-sequence equality ignoring colour? dup within eval
print('hash collisions across different players within same split dev:', g[g.sp=='dev'].hh.duplicated().sum())
g[['gid','hh','sp']].to_pickle('/tmp/x.pkl') if False else None
# C4
pools=pd.read_csv('data/pools_v2.csv',dtype={'player_id':str})
print('pools rows',len(pools), pools.split.value_counts().to_dict(), 'ids==dev∪hold',set(pools.player_id)==set(p2[p2.split!='train_v2'].player_id))
print('train_drop:',repr(open('data/train_drop.csv').read()))
gb=g.set_index('gid')
bad=0; ex=0
for r in pools.itertuples():
    full=[int(x) for x in r.full.split(';')]; core=[int(x) for x in r.core.split(';')]; qg=[int(x) for x in r.qgames.split(';')]
    allg=set(g[(g.player_id==r.player_id)&(g.color==r.colour)].gid)
    if set(full)!=allg or len(full)!=len(set(full)): bad+=1; print('full mismatch',r.player_id,len(full),len(allg))
    if not set(core)<=set(full) or not set(qg)<=set(core) or len(core)>30 or len(core)!=len(set(core)): bad+=1; print('core bad',r.player_id)
    sub=gb.loc[full+core]
    if not ((sub.player_id==r.player_id).all() and (sub.color==r.colour).all()): bad+=1
    # rank-007 question: check qgames against heldout
    q=h[h.player_id==r.player_id].iloc[0]
    key={(l,rw):gd for gd,l,rw in zip(g.gid,g.level,g.row)} if False else None
    if q.color!=r.colour or q.n_games!=len(qg): bad+=1; print('q mismatch',r.player_id)
    if len(core)<min(30,len(full)): bad+=1; print('core short',r.player_id,len(core),len(full))
print('C4 bad',bad,'core max',pools.n_core.max(),'n_q max',pools.n_q.max(),'min full',pools.n_full.min())
# colour-split check: all games of other colour are excluded from full: count
print('players with other-colour games excluded:', sum(1 for r in pools.itertuples() if len(g[(g.player_id==r.player_id)])!=r.n_full))
# qgames match rank-007 via (level,row)
key={(l,rw):gd for gd,l,rw in zip(g.gid,g.level,g.row)}
b2=0
for r in pools.itertuples():
    q=h[h.player_id==r.player_id].iloc[0]
    ex=[key[(q.level,int(s.split(':')[1]))] for s in q.games.split(';')]
    if ex!=[int(x) for x in r.qgames.split(';')]: b2+=1
print('qgames != rank-007 games:',b2)
