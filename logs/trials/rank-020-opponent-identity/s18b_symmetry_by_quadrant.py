"""Step 18b (label-free): for games in an unusual orientation where the TARGET is black (so the orientation is the
target's doing and the opponent is white), does the white opponent match the gallery better when the whole game is
turned so that black's first move lands in the usual upper-right quadrant?  Uses data/oppid/sym_probe.npz (s18).
Mean of the encoder's best class score per symmetry; s = 0 is the stored orientation.
"""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', '..', 'src')
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, 'cnn_v2'))
import oppid
import common as C

z = np.load(os.path.join(oppid.DATA, 'oppid', 'sym_probe.npz'))
perm = C.sym_perms()
g, mv = oppid.load_train(); tg, tmv = oppid.load_test()
np.set_printoptions(precision=2, suppress=True, linewidth=200)


def quad_id(p):
    y, x = np.divmod(p, 19)
    return np.where((x == 9) | (y == 9), 4, np.where(y < 9, np.where(x > 9, 0, 1), np.where(x > 9, 3, 2)))   # 0 UR, 1 UL, 2 LL, 3 LR


names = ['upper-right', 'upper-left', 'lower-left', 'lower-right']
for name, tab, mvs in (('dev', g.iloc[z['dev_gid']], mv), ('test', tg, tmv)):
    first = np.asarray(mvs)[tab['start'].to_numpy()]
    tb = (tab['color'] == 'B').to_numpy()
    top = z[name + '_top']
    q = quad_id(first)
    print(f'--- {name}')
    for qi in range(4):
        for who, m_ in (('target black (opponent white)', tb), ('target white (opponent black)', ~tb)):
            m = (q == qi) & m_
            if m.sum() < 30:
                continue
            canon = [s for s in range(8) if quad_id(perm[s][first[m][0]]) == 0]          # symmetries that send this quadrant to upper-right
            mean = top[m].mean(0)
            print(f'{names[qi]:12s} {who}: n {m.sum():5d} | mean best score per symmetry {mean} | to upper-right: s = {canon} | stored - best other = {mean[0] - mean[1:].max():+.2f}')
