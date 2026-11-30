# rank-002: tutorial inference on the test set

- **Date:** 2026-11-04
- **Track:** rank (競賽二)
- **Model:** rank-001 `best_model.pth`
- **Test data:** `data/aicup2026-go-dataset/test_2/tests/` (400 public + 400 private questions, 10,000 games)
- **What:** the tutorial's `predict` cell unchanged. It averages per-game softmax probabilities and takes the argmax.
  ```
  .venv\Scripts\python.exe -X utf8 tools\run_cells.py AICup-2026-Tutorial\rank-prediction.ipynb --cells 1,2,20,21 --set "TEST_DIR = '../data/aicup2026-go-dataset/test_2/tests'" --set "NPROC = 3" --out runs\rank-infer.ipynb
  ```
- **Time:** 2.6 min on the PC (GTX 1660 Ti): 71 s public, 75 s private.
- **Checks:** 800 rows; IDs and order match `sample_submission_rank.csv`; all 10,000 games parsed (0 failures), so no question fell back to the default `D`.
- **Predictions:** piled up at both ends: D 209, C 43, B 119, A 38, 1D 21, 2D 66, 3D 65, 4D 22, 5D 30, 6D 187.
- **Submission:** S001, public **0.4548**, 44/52. The tutorial's own run reports 0.4631.
- **Files:** `rank-infer.log`, `rank-infer.ipynb` (executed cells).
