"""Step 18 (label-free): are some TEST games stored in another board orientation than the players' usual one?

s17: on test, games whose first black move lies in an unusual quadrant are twice as common as on calib / dev and
are recognised half as often, while on calib / dev such games are recognised MORE often than usual ones (an odd
orientation is a habit). If part of the test games were rotated or mirrored, the identity matcher (which keeps
orientation on purpose) is blind on them and one of the 7 other symmetries should match much better.

For the opponent side of every test game and every dev core-pool game: the encoder's best class score under each
of the 8 symmetries (encoder run1, classifier rows; no label used).
Output: data/oppid/sym_probe.npz (top score and top class per set, side, symmetry).

    s18_symmetry_probe.py <run dir>
"""
import sys, os, time
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', '..', 'src')
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, 'cnn_v2')); sys.path.insert(0, os.path.join(SRC, 'sid'))
import common as C
import oppid, evalkit as ek
from infer import load_model

RUN = sys.argv[1]
OUT = os.path.join(oppid.DATA, 'oppid')
dev_ = torch.device('cuda')
model, ck = load_model(os.path.join(RUN, 'best.pth'), dev_)
W = torch.nn.functional.normalize(model.W.detach().float(), dim=1)
scale = model.scale
g, _ = oppid.load_train(); tg, _ = oppid.load_test()
part = g['player_id'].map(oppid.split_players()).to_numpy()
pid, players = g['player_id'].factorize()
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
amp, cl = C.fast_settings(dev_)
render = C.Renderer(dev_, half=amp, channels_last=cl)
res = {}
for name, tab, kind in (('test', tg, 'test'), ('dev', g.iloc[np.unique(ek.make_draws('dev', R=200)['gids'])], 'train')):
    if name == 'dev':
        assert (part[tab['gid'].to_numpy()] == 'dev').all()
    packed = C.Packed(kind, os.path.join(oppid.DATA))
    st, nm = tab['start'].to_numpy(np.int64), tab['n_moves'].to_numpy(np.int64)
    col = 1 - (tab['color'] == 'W').to_numpy().astype(np.int64)             # the OPPONENT's colour
    hd = (tab['hd'] == 1).to_numpy().astype(np.int64)
    top = np.zeros((len(tab), 8), np.float32); cls = np.zeros((len(tab), 8), np.int32)
    order = np.argsort(nm, kind='stable')
    t0 = time.time()
    with torch.no_grad():
        for s0 in range(0, len(tab), 384):
            idx = order[s0:s0 + 384]
            mv, cp = packed.gather(st[idx], nm[idx])
            t = lambda a: torch.as_tensor(a, device=dev_)
            for s in range(8):
                x = render(t(mv), t(cp), t(nm[idx]), t(col[idx]), torch.full((len(idx),), s, dtype=torch.long, device=dev_), t(hd[idx]))
                S = scale * model.embed(x).float() @ W.T
                v, i = S.max(1)
                top[idx, s] = v.cpu().numpy(); cls[idx, s] = i.cpu().numpy()
    res[name + '_top'] = top; res[name + '_cls'] = cls; res[name + '_gid'] = tab['gid'].to_numpy()
    print(f'{name}: {len(tab)} sides x 8 symmetries in {time.time() - t0:.0f} s', flush=True)
    del packed
np.savez(os.path.join(OUT, 'sym_probe.npz'), **res)

mv_tr = np.load(os.path.join(oppid.DATA, 'train_moves.npy'), mmap_mode='r'); mv_te = np.load(os.path.join(oppid.DATA, 'test_moves.npy'), mmap_mode='r')


def quad(p):
    y, x = np.divmod(p, 19)
    return np.where((x == 9) | (y == 9), 'centre', np.where(y < 9, np.where(x > 9, 'upper-right', 'upper-left'), np.where(x > 9, 'lower-right', 'lower-left')))


print('\nsymmetry s: bit 4 = mirror x, low 2 bits = quarter turns (cnn_v2.common.sym_perms); s = 0 is the stored orientation')
for name, tab, mvs in (('dev', g.iloc[res['dev_gid']], mv_tr), ('test', tg, mv_te)):
    top = res[name + '_top']
    q = quad(np.asarray(mvs)[tab['start'].to_numpy()])
    best = top.argmax(1)
    gain = top.max(1) - top[:, 0]
    print(f'{name}: stored orientation is the best of the 8 for {np.mean(best == 0):.3f} of sides; another one beats it by > 2.0 score units for {np.mean(gain > 2.0):.4f}, by > 4.0 for {np.mean(gain > 4.0):.4f}')
    for qv in ('upper-right', 'lower-right', 'upper-left', 'lower-left'):
        m = q == qv
        bc = np.bincount(best[m & (gain > 2.0)], minlength=8)
        print(f'   {qv:12s} n {m.sum():5d}: stored best {np.mean(best[m] == 0):.3f} | another better by > 2: {np.mean(gain[m] > 2.0):.4f}, > 4: {np.mean(gain[m] > 4.0):.4f} | which symmetry (by > 2): {bc.tolist()}')
