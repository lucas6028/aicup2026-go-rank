# tutorial/：官方 tutorial 的任務二檔案

來源是 [AILAB-NDHU/AICup-2026-Tutorial](https://github.com/AILAB-NDHU/AICup-2026-Tutorial) 的 commit `359e06f`，這裡只留任務二用得到的檔案。

| 檔案 | 和官方版比較 |
| --- | --- |
| `network.py` | 原封不動（`GoRankResNet`） |
| `utils.py` | 原封不動（SGF 解析、特徵） |
| `rank-prediction.ipynb` | 有修改，見下方 |
| `rank_workers.py` | 新增：notebook 裡的特徵抽取 worker 搬出來 |
| `rank_infer.py` | 新增：預測時解析 SGF 的 worker，只依賴 numpy 與 utils |

為什麼要改：Windows 用 `spawn` 啟動子進程，子進程找不到定義在 notebook 裡的函式，所以 worker 要搬到可以 import 的 `.py`。另外為了 6 GB 的 GTX 1660 Ti，notebook 做了以下調整：

- `BATCH_SIZE` 從 256 改成 128。
- `NPROC` 從 8 改成 6。
- 只有硬體原生支援時才用 bf16。
- `predict()` 前先釋放 DataLoader worker。

Kaggle 上的訓練（`../kaggle/`）用回 baseline 設定：batch 256、fp32。

notebook 用相對路徑（`./training`、`./tests`、`./rank-features`、`./rank-trained-models`），所以要在這個資料夾裡執行。`training`、`tests` 這兩個連結的建法見 `../README.md`。
