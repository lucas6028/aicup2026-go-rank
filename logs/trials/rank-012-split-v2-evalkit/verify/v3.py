import pandas as pd, hashlib, io
L=['D','C','B','A','1D','2D','3D','4D','5D','6D']
pl=pd.read_csv('data/players.csv',dtype=str); h=pd.read_csv('logs/trials/rank-007-heldout-questions/heldout_questions.csv',dtype={'player_id':str})
sp=dict(zip(pl.player_id,['dev' if s=='val' else 'train_v2' for s in pl.split]))
for l in L:
    k=((pl.split=='val')&(pl.level==l)).sum(); q=h[h.level==l]
    for pid in q[(q.order>=k)&(q.order<k+50)].player_id: sp[pid]='holdout'
o=pl[['player_id','level','n_games']].copy(); o['split']=o.player_id.map(sp); o=o.sort_values('player_id',kind='stable')
b=o.to_csv(index=False,lineterminator='\n').encode()
print('my sha',hashlib.sha256(b).hexdigest()); print('file sha',hashlib.sha256(open('data/players_v2.csv','rb').read()).hexdigest())
