import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e1_questions.npz"))
L, N, LA, REC = z["L"], z["N"], z["LA"], z["REC"]
k = np.rint(REC * N).astype(int); s = score(decode(LA), L); ex = (decode(LA) == L)
print("A alone on 7,680 gallery questions by number of opponent sides recognised with top p > 0.5")
for lo, hi in ((0,0),(1,1),(2,2),(3,3),(4,5),(6,8),(9,20)):
    m = (k >= lo) & (k <= hi)
    print("  k=%d..%d: %5d questions, score %.3f, exact %.3f, mean n %.1f" % (lo, hi, m.sum(), s[m].mean(), ex[m].mean(), N[m].mean()))
for n in SZ:
    m = N == n; print("  n=%d: mean k %.2f, score %.3f | k=0 share %.3f" % (n, k[m].mean(), s[m].mean(), (k[m] == 0).mean()))
