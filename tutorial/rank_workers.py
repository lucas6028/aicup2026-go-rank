"""棋力預測 notebook 的多進程 worker 函式。

這些函式放在獨立的 `.py` 而不是 notebook 內，原因是 Windows / macOS 的多進程
使用 `spawn` 啟動：子進程要用 import 的方式找到 worker 函式，定義在 notebook
`__main__` 裡的函式它找不到。Linux 的 `fork` 沒有這個限制，但放在這裡兩邊都能跑。

原本讀取 notebook 全域變數的地方（PER_SHARD、RANK_TO_ID）改成參數傳入。
"""
import time

import torch
import webdataset as wds

from utils import SGFParseRankPrediction


def extract_worker(df_part, pattern, wid, per_shard, rank_to_id):
    """抽一份切片的特徵並寫成分片。每個進程獨立持有 parser 與 ShardWriter。"""
    parser = SGFParseRankPrediction()
    written = bad = 0
    t0 = time.time()
    with wds.ShardWriter(pattern, maxcount=per_shard, verbose=0) as sink:
        for _, row in df_part.iterrows():
            feat, err = parser.features_from_sgf_content(row['sgf_content'])
            if err is not None:
                bad += 1
                continue
            sink.write({
                '__key__': '%s_%s' % (row['rank'], row['game_id']),
                'features.npy': feat,
                'label.txt': str(row['rank']),
                'rank_idx.txt': str(rank_to_id[row['rank']]),
                'game_name.txt': str(row['game_id']),
            })
            written += 1
            if written % 20000 == 0:
                print('  [w%d] %d/%d  %.0f 分'
                      % (wid, written, len(df_part), (time.time() - t0) / 60),
                      flush=True)
    print('  [w%d] 寫入 %d 筆（解析失敗 %d）%.1f 分'
          % (wid, written, bad, (time.time() - t0) / 60), flush=True)


def decode_sample(sample):
    return (torch.from_numpy(sample['features.npy']).float(),
            torch.tensor(int(sample['rank_idx.txt']), dtype=torch.long),
            sample['game_name.txt'])
