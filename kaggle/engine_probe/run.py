import os, hashlib, gzip
R = '/kaggle/input/aicup2026-go-engine-data'
for dp, dn, fn in os.walk(R):
    print('DIR', dp, flush=True)
    for f in fn:
        p = os.path.join(dp, f)
        sz = os.path.getsize(p)
        if sz > 50e6:
            raw = open(p, 'rb').read()
            magic = raw[:2].hex()
            print('FILE', p, sz, 'magic', magic, 'sha', hashlib.sha256(raw).hexdigest(), flush=True)
            if raw[:2] == bytes([0x1f, 0x8b]):
                print('  gunzip sha', hashlib.sha256(gzip.decompress(raw)).hexdigest(), flush=True)
        else:
            print('FILE', p, sz, flush=True)
