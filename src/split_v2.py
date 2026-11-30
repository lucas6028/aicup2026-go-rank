"""rank-012: split v2 (train_v2 / dev / holdout) and the dev/holdout game pools.

dev     = rank-010 'val' players (data/players.csv), unchanged.
holdout = per level, rank-007 `order` k..k+49 right after that level's dev players (k = #dev players).
train_v2= everyone else.
Pools (data/pools_v2.csv): for each dev/holdout player, the rank-007 question colour, all gids of that colour
('full'), and 'core' = rank-007 question games + seeded extra same-colour games up to 30.

Usage (from Task2_Project/):  python -X utf8 src/split_v2.py
"""
import hashlib
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
HELD = os.path.join(ROOT, 'logs', 'trials', 'rank-007-heldout-questions', 'heldout_questions.csv')
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
N_HOLD, CORE_MAX, POOL_SEED = 50, 30, 12


def seq_hashes(g, moves):
    st, n = g['start'].to_numpy(), g['n_moves'].to_numpy()
    return np.array([int.from_bytes(hashlib.blake2b(moves[s:s + k].tobytes(), digest_size=8).digest(), 'little')
                     for s, k in zip(st, n)], dtype=np.uint64)


def main():
    pl = pd.read_csv(os.path.join(DATA, 'players.csv'), dtype={'player_id': str})
    h = pd.read_csv(HELD, dtype={'player_id': str})
    assert pl.player_id.is_unique and len(pl) == 8007
    order = h.set_index('player_id')['order']
    split = pd.Series('train_v2', index=pl.player_id)
    split[pl.loc[pl.split == 'val', 'player_id']] = 'dev'
    for lv in LEVELS:
        q = h[h.level == lv].sort_values('order')
        dev_ids = set(pl.loc[(pl.split == 'val') & (pl.level == lv), 'player_id'])
        k = len(dev_ids)
        assert set(q.player_id.iloc[:k]) == dev_ids, 'dev is not the first k by order for ' + lv
        hold = q.player_id.iloc[k:k + N_HOLD]
        assert len(hold) == N_HOLD and not (set(hold) & dev_ids)
        split[hold] = 'holdout'
    out = pl[['player_id', 'level', 'n_games']].copy()
    out['split'] = split.reindex(out.player_id).to_numpy()
    out = out.sort_values('player_id', kind='stable').reset_index(drop=True)
    assert out.player_id.is_unique and len(out) == 8007
    assert (out[out.split == 'dev'].set_index('player_id').level ==
            pl[pl.split == 'val'].set_index('player_id').level.reindex(out[out.split == 'dev'].player_id)).all()

    g = pd.read_csv(os.path.join(DATA, 'train_games.csv'), dtype={'player_id': str})
    moves = np.load(os.path.join(DATA, 'train_moves.npy'), mmap_mode='r')
    assert (g.groupby('player_id')['level'].nunique() == 1).all(), 'player in two levels'
    assert set(g.player_id) == set(out.player_id)
    g['hh'] = seq_hashes(g, moves)
    g = g.merge(out[['player_id', 'split']], on='player_id')
    tr = set(g.loc[g.split == 'train_v2', 'hh'])
    ev = set(g.loc[g.split != 'train_v2', 'hh'])
    both = tr & ev
    print('identical move sequences train_v2 vs dev/holdout:', len(both))
    assert not both, 'move-sequence leakage'
    dh = set(g.loc[g.split == 'dev', 'hh']) & set(g.loc[g.split == 'holdout', 'hh'])
    print('identical move sequences dev vs holdout:', len(dh))
    assert not dh

    out.to_csv(os.path.join(DATA, 'players_v2.csv'), index=False, lineterminator='\n')
    path = os.path.join(DATA, 'players_v2.csv')
    sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    cnt = out.groupby(['level', 'split']).size().unstack(fill_value=0).reindex(LEVELS)
    gm = g.groupby(['level', 'split']).size().unstack(fill_value=0).reindex(LEVELS)
    print('players per level:\n', cnt.to_string())
    print('game share per split per level:\n', (gm.div(gm.sum(1), axis=0)).round(3).to_string())
    print('total players', out.split.value_counts().to_dict(), 'games', g.split.value_counts().to_dict())
    print('players_v2.csv SHA-256', sha)

    # ---- pools
    drop = set(pd.read_csv(os.path.join(DATA, 'train_drop.csv')).gid)
    key = {(l, r): gid for gid, l, r in zip(g.gid, g.level, g.row)}
    rng = np.random.default_rng(POOL_SEED)
    sel = out[out.split != 'train_v2']
    hq = h.set_index('player_id')
    gp = {k: v for k, v in g.groupby(['player_id', 'color']).gid}
    rows = []
    for pid, lv, sp in zip(sel.player_id, sel.level, sel.split):   # sorted by player_id: deterministic
        q = hq.loc[pid]
        qg = []
        for ref in q.games.split(';'):
            stem, r = ref.split(':')
            assert stem == 'train_' + lv
            qg.append(int(key[(lv, int(r))]))
        full = sorted(int(x) for x in gp[(pid, q.color)] if int(x) not in drop or int(x) in set(qg))
        assert set(qg) <= set(full) and len(set(qg)) == len(qg) == q.n_games
        extra = [x for x in full if x not in set(qg)]
        need = max(0, CORE_MAX - len(qg))
        pick = sorted(rng.choice(extra, min(need, len(extra)), replace=False).tolist()) if need and extra else []
        core = qg + pick
        rows.append(dict(player_id=pid, level=lv, split=sp, colour=q.color, order=int(q.order),
                         n_q=len(qg), n_full=len(full), n_core=len(core),
                         qgames=';'.join(map(str, qg)),
                         core=';'.join(map(str, core)), full=';'.join(map(str, full))))
    pools = pd.DataFrame(rows)
    pre = os.path.join(DATA, 'pools_v2_preA1.csv')
    pools.to_csv(pre, index=False, lineterminator=chr(10))
    print('pre-A1 pools: %d players, core mean %.1f' % (len(pools), pools.n_core.mean()))
    print('pools_v2_preA1.csv SHA-256', hashlib.sha256(open(pre, 'rb').read()).hexdigest())

    # Amendment A1: test has no HD>=2 game, so pools drop them (strict subsets of the pre-A1 lists).
    hdf = os.path.join(DATA, 'train_hd.csv')
    print('train_hd.csv SHA-256', hashlib.sha256(open(hdf, 'rb').read()).hexdigest())
    hd = pd.read_csv(hdf).set_index('gid')['hd']
    assert len(hd) == 1000000
    bad = set(hd.index[hd.to_numpy() >= 2])
    touched = 0
    for c in ('qgames', 'core', 'full'):
        old = pools[c].fillna('').map(lambda t: [int(x) for x in t.split(';') if x])
        new_l = old.map(lambda l: [x for x in l if x not in bad])
        if c == 'qgames':
            touched = int((old.map(len) != new_l.map(len)).sum())
            print('rank-007 question games with HD>=2: %d games in %d of %d dev/holdout questions' % (
                int((old.map(len) - new_l.map(len)).sum()), touched, len(pools)))
            for sp in ('dev', 'holdout'):
                m = pools.split == sp
                print('  %s: %d games removed in %d questions' % (sp, int((old[m].map(len) - new_l[m].map(len)).sum()),
                                                                  int((old[m].map(len) != new_l[m].map(len)).sum())))
        pools[c] = new_l.map(lambda l: ';'.join(map(str, l)))
        pools['n_' + {'qgames': 'q', 'core': 'core', 'full': 'full'}[c]] = new_l.map(len)
    for c in ('qgames', 'core', 'full'):
        assert not any(int(x) in bad for t in pools[c].fillna('') for x in t.split(';') if x)
    assert all(set(a.split(';')) - {''} <= set(b.split(';')) for a, b in zip(pools.core.fillna(''), pd.read_csv(pre).core.fillna('')))
    assert all(set(a.split(';')) - {''} <= set(b.split(';')) for a, b in zip(pools.qgames.fillna(''), pools.core.fillna('')))
    print('questions with 0 games left: qgames %d, core %d, full %d' % (
        (pools.n_q == 0).sum(), (pools.n_core == 0).sum(), (pools.n_full == 0).sum()))
    print('A1 pools: core mean %.1f min %d, full mean %.1f min %d, qgames min %d' % (
        pools.n_core.mean(), pools.n_core.min(), pools.n_full.mean(), pools.n_full.min(), pools.n_q.min()))
    pools.to_csv(os.path.join(DATA, 'pools_v2.csv'), index=False, lineterminator=chr(10))
    print('pools_v2.csv SHA-256', hashlib.sha256(open(os.path.join(DATA, 'pools_v2.csv'), 'rb').read()).hexdigest())


if __name__ == '__main__':
    main()
