# AI CUP 2026 圍棋：競賽二（從棋譜預測玩家棋力等級）

TEAM_11005 的競賽二程式碼與完整實驗紀錄。

**題目**：每題給同一位玩家的 5–20 盤棋，要猜出他的等級（D、C、B、A、1D–6D，共 10 級）。猜中得 1 分，差一級得 1/e（約 0.368），其他 0 分。

## 成績

最終提交是 **S019**，由 `logs/trials/rank-030-prior-shift/r30.py test` 產生，檔案存在 `logs/submissions/2026-11-19_0808_rank_c6-weights-prior.csv`。

| | dev | holdout | Public | Private |
| --- | --- | --- | --- | --- |
| S019 | 0.7803 ± 0.0094 | 0.7891 ± 0.0098 | 0.7735（8/153） | **0.7680（第 11 名）** |

- dev 與 holdout 是本機驗證，題目裡的玩家都沒出現在訓練用的玩家中；holdout 只在候選答案產生後讀一次。
- 每次上傳的分數見 `logs/submissions.csv`；每次實驗的指令、結果與決定見 `logs/trials/rank-NNN-*/notes.md`，索引在 `logs/README.md`。

## 方法概要

最終系統把兩個部分的 log 分數加權相加，再解碼成答案：

1. **堆疊模型（L1 stack，rank-017）**：把每盤棋的多種預測合併成每題 10 個等級的 log 機率。來源有：
   - `cnn_v2`：自行訓練的單盤 CNN（Kaggle）
   - `humansl`：KataGo humanSL 網路（`b18c384nbt-humanv0`）在各段位設定下對實際落子給的機率
   - `engine8`：KataGo 引擎估計的每手失分
   - `permove`、`permove_opp`：逐手棋力模型，分別看玩家自己與對手的落子
   - `hand`、`spread8`：手工特徵與分數分布的尾端統計
2. **方向 A：對手身分（rank-020、rank-024）**：訓練棋譜裡的匿名對手約 64% 是訓練集裡有標籤的玩家。用自行訓練的棋風編碼器（`sid_all_d20`、`sid_all_w192`）從單盤棋認出對手，再用對手的已知等級推目標玩家的等級，輸出每題 10 級的 log 分數 `LLa`。只用訓練集標籤，沒有用到任何測試標籤。
3. **合併與解碼（C6，rank-030）**：`z = 0.5512 × stack + 0.7912 × LLa`（兩個權重在有標籤的 calib + dev 題組上以交叉熵擬合），加上依題目盤數的等級先驗（λ = 1.00；用測試題自己的答案分布估計，不需要標籤，並經 5% 概似比檢定），最後取期望分數最大的答案，不限制各級題數。

對手辨識利用的是資料集的組成方式，不是把棋力看得更準。不用它的純堆疊模型是 S009（dev 0.6762，Public 0.6312）。詳見 `logs/trials/rank-020-opponent-identity/notes.md` 第 0 節。

## 環境

- Python 3.11（實驗全部用 3.11.9），Windows 11；完整版本鎖定見 `requirements-lock.txt`。
- 重現 S019 只需要 numpy、pandas、scipy。重新訓練才需要 torch 2.6.0+cu124 與 NVIDIA GPU。

```
uv venv .venv --python 3.11
# 只重現 S019：
uv pip install --python .venv/Scripts/python.exe numpy==2.4.6 pandas==3.0.6 scipy==1.17.1
# 要重新訓練（Windows + NVIDIA 顯卡）：
uv pip install --python .venv/Scripts/python.exe torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Mac / Linux 把 `.venv/Scripts/python.exe` 換成 `.venv/bin/python`。指令都要加 `-X utf8`（或設 `PYTHONUTF8=1`），並在 repo 根目錄執行。

## 資料

官方資料不放進 git。程式從 repo 的**上一層**找 `Go_Dataset/`，請這樣擺：

```
<任意資料夾>/
├── Go_Dataset/
│   ├── training/       訓練集 v1.0 的 10 個 train_*.csv
│   └── task2_tests/    rank_prediction_test_public.csv、rank_prediction_test_private.csv、sample_submission_rank.csv
└── aicup2026-go-rank/  本 repo
```

- **訓練集 v1.0**：<https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/v1.0/aicup2026_go_training.tar.xz>。整條管線用 v1.0 建立；v1.1 只多了 `HD[n]` 標記，只有重建 `data/train_hd.csv` 時才需要。
- **測試集**：在 AIdea 競賽頁面登入後下載，沒有公開網址。

再建兩個連結，讓 `tutorial/` 也讀得到資料：

```
:: Windows（cmd，在 repo 根目錄）
mklink /J tutorial\training ..\Go_Dataset\training
mklink /J tutorial\tests ..\Go_Dataset\task2_tests

# Mac / Linux
ln -s ../../Go_Dataset/training tutorial/training
ln -s ../../Go_Dataset/task2_tests tutorial/tests
```

刪連結時只刪連結本身（Windows `rmdir tutorial\training`，Mac / Linux `rm tutorial/training`）。不要用 `rm -r`、`Remove-Item -Recurse` 或 `git clean -fdx`，它們可能跟著連結刪掉真正的資料。

## 重現 S019（逐位元組相同，只用 CPU，約 4 分鐘）

最終步驟的輸入是許多 GPU 模型的輸出。這些凍結的中間檔放在 GitHub Release，不必重新訓練。

1. 下載 [Release `s019`](https://github.com/lucas6028/aicup2026-go-rank/releases/tag/s019) 的 `s019-frozen-inputs.zip`（約 20 MB），在 repo 根目錄解壓，得到 `data/`。可用 zip 裡的 `SHA256SUMS.txt` 核對。
2. 從官方資料打包棋譜（約 3 分鐘，產生約 550 MB 的 `data/train_games.csv`、`train_moves.npy`、`test_games.csv`）：
   ```
   .venv\Scripts\python.exe -I -X utf8 src\preprocess.py build
   ```
3. 產生答案（幾秒）：
   ```
   .venv\Scripts\python.exe -X utf8 logs\trials\rank-030-prior-shift\r30.py test
   ```
   輸出 `logs/trials/rank-030-prior-shift/candidates/candidate_20261119_c6_weights_prior.csv`，SHA-256 應為 `f64bc4a248f6274c2fadf3317d1aef821749546af18430c0fe29277a6ccc79c7`，和上傳檔 `logs/submissions/2026-11-19_0808_rank_c6-weights-prior.csv` 完全相同。log 會印出權重 (0.5512, 0.7912)、λ = 1.00，以及 `weights (1, 1) and no prior reproduce S018: 800 / 800`。

2026-11-30 在只有本 repo、Release 檔與官方資料的全新資料夾實際跑過這三步，結果逐位元組相同。

Release 內容：

| 檔案 | 內容 | 產生方式 |
| --- | --- | --- |
| `data/stack/test_qlogp_l1_ord_tau_full_20261110.npz` | 測試集 800 題的堆疊 log 機率 | rank-017 `build_final_l1.py` |
| `data/stack/oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz` | dev 題組的堆疊 out-of-fold log 機率 | `src/stacker.py devcv`（rank-017 stage F） |
| `data/oppid/stack_dev2calib.npz` | calib 題組的堆疊 log 機率（只用 dev 擬合） | rank-020 `s7_dev2calib.py` |
| `data/oppid/{all,xdev,val}/LL_*_e2dp.npz` | 方向 A 在測試、dev、calib 的 `LLa` | rank-024 `run_chain.sh e2dp ...`、`src/idpipe.py` |
| `data/train_hd.csv` | 每盤訓練棋的 `HD[n]` | `src/hd_v11.py verify`（需要 v1.0 與 v1.1） |
| `data/players_v2.csv`、`data/pools_v2.csv` | 按玩家切的 calib / dev / holdout | `src/split_v2.py` |
| `data/humansl/calib_pool.csv` | calib 玩家的棋譜清單 | `kaggle/humansl/build_calib.py` |
| `data/draws_dev_core_200_0.npz` | dev 的抽題 | `src/evalkit.py selftest` |

## 從頭重新訓練（只能得到近似結果）

整條管線跨十幾個 Kaggle GPU kernel 與本機 GPU 工作，合計 50 小時以上的 GPU 時間。GPU 訓練本身不具決定性，Kaggle 的 torch 版本也和本機不同，所以重新訓練**不會**得到逐位元組相同的檔案。程式裡有兩道檢查會擋下重新產生的檔案，重新訓練時要自行拿掉或改成警告：

- `src/stacker.py` 的 `verify_files`：凍結模型的每個來源檔，SHA-256 必須和凍結時的紀錄相同。
- `r30.py` 第 236 行：`assert` 權重 (1, 1) 必須重現 S018。

步驟依序如下，指令與執行時間見各 `logs/trials/rank-NNN-*/notes.md`：

| 步驟 | 程式 | 在哪跑 | 紀錄 |
| --- | --- | --- | --- |
| 1. 打包、資料檢查、按玩家切 | `src/preprocess.py build / audit / split / check` | 本機 CPU | rank-010 |
| 2. HD 表 | `src/hd_v11.py verify`（第 11 行路徑寫死，請改成自己的 v1.0、v1.1 位置） | 本機 CPU | rank-016 |
| 3. 切 v2、抽題 | `src/split_v2.py`、`src/evalkit.py selftest` | 本機 CPU | rank-012 |
| 4. 單盤 CNN | `kaggle/cnn-v2/push.py`、`src/cnn_v2/` | Kaggle T4，約 8 小時 | rank-013 |
| 5. humanSL 特徵 | `kaggle/humansl*/`、`src/humansl_feats.py` | Kaggle T4，約 2 小時 | rank-008、rank-014 |
| 6. 引擎失分 | `kaggle/engine8/`、`src/engine_feats.py`、`src/engine8_check.py` | Kaggle 2×T4，約 7 小時 | rank-018 |
| 7. 逐手模型 | `kaggle/permove/build.py`、`src/permove/` | Kaggle T4 約 8.6 小時＋本機 GPU 約 7 小時 | rank-015、rank-019 |
| 8. 手工特徵 | `src/handfeat.py build` | 本機 CPU | rank-017 |
| 9. 堆疊 | `src/stacker.py devcv`、rank-017 `build_final_l1.py`、rank-020 `s7_dev2calib.py` | 本機 CPU | rank-017、rank-020 |
| 10. 棋風編碼器 | `kaggle/r24/push.py <jobs.json>`、`src/sid/` | Kaggle 2×T4，約 19 小時 | rank-024 |
| 11. 方向 A | `src/oppid.py`、`src/idpipe.py`、rank-024 `run_chain.sh` | 本機 CPU | rank-020、rank-024 |
| 12. 合併與解碼 | rank-030 `r30.py fit / dev / calib / test` | 本機 CPU | rank-030 |

外部下載（放在 `ext/`，不進 git）：

- KataGo v1.18.1：<https://github.com/lightvector/KataGo/releases/tag/v1.18.1>
- humanSL 網路 `b18c384nbt-humanv0.bin.gz`：<https://github.com/lightvector/KataGo/releases/tag/v1.15.0>
- 引擎網路 `kata1-b18c384nbt-s9996604416-d4316597426.bin.gz`：<https://katagotraining.org/>

已知缺口（重新訓練時要自己補）：

- Kaggle kernel 與 dataset 都是 `haoping6028` 帳號下的私人資源。請把各 `kernel-metadata.json` 與 push 腳本裡的帳號換成自己的。
- 有幾步只留下 log，沒有留下完整指令：stage F 的 `stacker.py devcv` 參數、`s7_dev2calib.py`、calib 的 e2dp 擬合、從 Kaggle 下載輸出到 `data/` 的指令。
- 部分 `.sh`、`src/hd_v11.py` 與 rank-011 `verify_candidates.py` 寫死了作者電腦上的絕對路徑。
- rank-024 notes 記載 `idpipe.py` 在部分產物寫出後又修改過，現在的程式不保證和產生那些檔案時完全相同。

## 重要模組

| 模組 | 輸入 | 輸出 |
| --- | --- | --- |
| `src/preprocess.py` | `tutorial/training`、`../Go_Dataset/task2_tests` | `data/` 打包棋譜、`audit.txt`、`players.csv` |
| `src/go_data.py` | `data/` 打包棋譜 | 每盤棋的落子與提子；`render_tutorial` 重建 tutorial 的輸入平面（和 `tutorial/utils.py` 逐位元相同） |
| `src/evalkit.py` | `data/players_v2.csv`、`pools_v2.csv` | dev / holdout 抽題、評分、期望分數解碼 |
| `src/stacker.py` | 各來源的每盤預測（`data/preds/`） | `data/stack/` 每題 log 機率、凍結模型與 SHA 清單 |
| `src/oppid.py`、`src/idpipe.py` | 編碼器嵌入（`data/sid/`）、訓練玩家名冊 | `data/oppid/*/LL_*.npz`（方向 A） |
| `logs/trials/rank-030-prior-shift/r30.py` | 上述堆疊與方向 A 檔案 | 上傳檔 `candidates/*.csv` |
| `src/rank_logits.py`、`src/rank_aggregate.py` | tutorial 模型權重 | 初期管線（S001–S003）的每盤 logits 與合併規則 |
| `src/run_cells.py` | notebook | 不開 Jupyter 執行指定 cell（長時間工作用） |

## 資料夾

```
aicup2026-go-rank/
├── tutorial/   官方 tutorial 的任務二檔案（AILAB-NDHU/AICup-2026-Tutorial commit 359e06f，Windows 版修改，見 tutorial/README.md）
├── src/        前處理、特徵、模型、堆疊、對手辨識
├── kaggle/     各 Kaggle kernel 的產生與上傳腳本
├── logs/       trials/（每次實驗）、submissions/（每次上傳，逐位元組保存）、submissions.csv
├── data/       前處理與中間產物（不進 git；從 Release 下載或自行產生）
└── ext/        KataGo 執行檔與網路（不進 git；自行下載）
```

## 初期管線（tutorial 模型，S001–S003）

tutorial 的 `GoRankResNet` 在 Kaggle T4 訓練 5 epochs（rank-001），單盤驗證準確率 24.4%；每題把每盤的 log 機率平均（S002，Public 0.5174）。這個模型不在最終系統裡，權重 `best_model.pth`（101 MB）也沒有發佈。

```
.venv\Scripts\python.exe -X utf8 src\rank_logits.py test --out logs\trials\<資料夾>
.venv\Scripts\python.exe -X utf8 src\rank_aggregate.py logs\trials\<資料夾> --rule logprob-argmax --write <輸出.csv>
```

## 備註

- 本 repo 從團隊私人 repo 的 `Task2_Project/` 匯出，所以 notes.md 裡的 `Task2_Project/` 就是本 repo 的根目錄。2026-11-08 以前（rank-001～003）的路徑對照表見 `logs/README.md`。
- 開發過程使用 Anthropic 的 Claude Code 協助撰寫程式、執行與紀錄實驗。
