import numpy as np, pandas as pd, hashlib, time
t=time.time()
g=pd.read_csv('data/train_games.csv',dtype={'player_id':str}); p2=pd.read_csv('data/players_v2.csv',dtype=str)
assert (g.gid.values==np.arange(len(g))).all()
sp=g.player_id.map(p2.set_index('player_id').split).values
mv=np.load('data/train_moves.npy',mmap_mode='r'); st=g.start.values; nm=g.n_moves.values
hh=[hashlib.sha1(mv[s:s+n].tobytes()).digest() for s,n in zip(st,nm)]
print('hashed',time.time()-t,flush=True)
S={k:set(h for h,s in zip(hh,sp) if s==k) for k in ['train_v2','dev','holdout']}
print('train∩dev',len(S['train_v2']&S['dev']),'train∩hold',len(S['train_v2']&S['holdout']),'dev∩hold',len(S['dev']&S['holdout']),flush=True)
print('players in >1 level',(g.groupby('player_id')['level'].nunique()>1).sum(),flush=True)
pools=pd.read_csv('data/pools_v2.csv',dtype={'player_id':str})
print('pools rows',len(pools),pools.split.value_counts().to_dict(),'ids==dev∪hold',set(pools.player_id)==set(p2[p2.split!='train_v2'].player_id))
print('train_drop:',repr(open('data/train_drop.csv').read()))
h=pd.read_csv('logs/trials/rank-007-heldout-questions/heldout_questions.csv',dtype={'player_id':str}).set_index('player_id')
key={(l,r):i for i,l,r in zip(g.gid,g.level,g.row)}
grp={k:set(v) for k,v in g.groupby(['player_id','color']).gid}
pcnt=g.groupby('player_id').size()
bad=0; other=0
pid=g.player_id.values; col=g.color.values
for r in pools.itertuples():
    full=[int(x) for x in r.full.split(';')]; core=[int(x) for x in r.core.split(';')]; qg=[int(x) for x in r.qgames.split(';')]
    if set(full)!=grp[(r.player_id,r.colour)] or len(full)!=len(set(full)): bad+=1; print('full',r.player_id)
    if not(set(core)<=set(full) and set(qg)<=set(core) and len(core)<=30 and len(core)==len(set(core))): bad+=1; print('core',r.player_id)
    if len(core)<min(30,len(full)): bad+=1
    for x in full+core:
        if pid[x]!=r.player_id or col[x]!=r.colour: bad+=1
    q=h.loc[r.player_id]
    if q.color!=r.colour or [key[(q.level,int(s.split(':')[1]))] for s in q.games.split(';')]!=qg: bad+=1; print('q',r.player_id)
    if pcnt[r.player_id]!=len(full): other+=1
print('C4 bad',bad,'core max',pools.n_core.max(),'players with other-colour games excluded from full:',other,'min n_full',pools.n_full.min(),flush=True)
