"""rank-031 check: turning the planes drawn under symmetry s back with canon_perm gives the planes of s = 0 (CPU)."""
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'src', 'cnn_v2')); sys.path.insert(0, os.path.join(ROOT, 'src', 'sid'))
import common as C
import oppid
dev = torch.device('cpu')
g, _ = oppid.load_train()
packed = C.Packed('test', os.path.join(ROOT, 'data'))
tg, _ = oppid.load_test()
t = tg.iloc[:16]
mv, cp = packed.gather(t['start'].to_numpy(np.int64), t['n_moves'].to_numpy(np.int64))
render = C.Renderer(dev, half=False, channels_last=False)
T = lambda a: torch.as_tensor(a)
n, co, hd = T(t['n_moves'].to_numpy(np.int64)), T((t['color'] == 'W').to_numpy().astype(np.int64)), T((t['hd'] == 1).to_numpy().astype(np.int64))
x0 = render(T(mv), T(cp), n, co, torch.zeros(16, dtype=torch.long), hd)
ok = True
for s in range(8):
    xs = render(T(mv), T(cp), n, co, torch.full((16,), s, dtype=torch.long), hd)
    perm = render.perm[s][:C.NPT]
    back = xs.reshape(16, C.CIN, C.NPT)[:, :, perm].reshape(16, C.CIN, C.SIZE, C.SIZE)
    same = bool((back == x0).all())
    moved = bool((xs != x0).any())
    print('s = %d: turned back equals s = 0: %s | planes differ before turning back: %s' % (s, same, moved))
    ok &= same and (moved or s == 0)
print('CHECK', 'PASS' if ok else 'FAIL')
