"""棋力預測推論用的 Pool worker 函式。

獨立成一個模組的原因：Windows 的 spawn 會讓每個 Pool 子進程各自 import 這個模組。
這裡只依賴 numpy 與 utils，不 import torch 或 webdataset，
每個子進程可省下約 600 MB 的虛擬記憶體（commit）。
"""
from utils import SGFParseRankPrediction

# 給 multiprocessing.Pool 用的頂層 parser（每個子進程 import 時各建一份）
_infer_parser = SGFParseRankPrediction()


def sgf_to_features(sgf_content):
    """給 multiprocessing.Pool 用的頂層函式。"""
    feat, err = _infer_parser.features_from_sgf_content(sgf_content)
    return None if err is not None else feat
