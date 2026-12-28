# Consistency under mild texture suppression: NEU-CLS

ResNet-50 classifier for six steel surface defects: crazing, inclusion, patches, pitted surface,
rolled-in scale, scratches.

| Cond. | Training loss |
|---|---|
| A | CE on clean images |
| B | ½[CE(x) + CE(T(x))], T = bilateral filter |
| C | B + λ·KL(p(x) ‖ p(T(x))), gradients through both |
| C2 | as C, clean prediction detached (diagnostic) |
| D | CE(x) + 12·JS over x and two AugMix views |

## Test-set results (mean of 3 seeds)

| Condition | Clean macro-F1 | Noise macro-F1 |
|---|---|---|
| A | 1.000 | 0.412 |
| B | 1.000 | 0.469 |
| C | 1.000 | 0.452 |
| C2 | 1.000 | 0.479 |
| D | 1.000 | 0.533 |

[`notebooks/results.ipynb`](notebooks/results.ipynb) shows all tables, plots and a demo with saved outputs, so it can be read without running anything.
To rerun it: `pip install notebook`, then `jupyter notebook notebooks/results.ipynb`.

## Seed study with 20 new seeds

C minus B in noise macro-F1 was +0.030 (95% interval -0.012 to +0.072):
no evidence of a difference. Details in [`seed_study/RESULTS.md`](seed_study/RESULTS.md); comparison with the Part 1 plan in [`PART1_COMPARISON.md`](PART1_COMPARISON.md).

## How to run and test (Windows PowerShell)

### Get the project

Clone the repository, or on the GitHub page click **Code**, then **Download ZIP** (about 1.6 GB, trained
models and dataset included), and unzip it. Open PowerShell in the folder that contains this README. Keep about 8 GB of disk space free
for the project and the Python packages.

### 1. Install

Needs Python 3.13. No GPU is needed for testing.

```powershell
py -3.13 -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` first.
On Linux or macOS use `python3 -m venv .venv` and `source .venv/bin/activate`, and write paths with `/`.

### 2. Check the code

```powershell
pytest
```

Expected: `6 passed`. This needs no data and no model.

### 3. Add the data

The dataset is included in this repository as `neu-cls.zip` (in the project root, next to this README).
NEU-CLS (1,800 grayscale 200×200 BMP files, 300 per class) is by
Kechen Song and Yunhui Yan, Northeastern University.

Unpack it into `data\NEU-CLS` and check it:

```powershell
python -m neu.get_data neu-cls.zip
```

Expected: `1800 images verified`. The script compares every image with the checksums in
`manifests/images.csv`. It also accepts the original `.rar` or an unpacked folder.
The original files are on the [NEU surface defect database page](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm)
([Google Drive](https://drive.google.com/open?id=1NGlXT9sIaQpyxUoT6MLKm1Pr6x8oxOvc),
[Baidu Pan](https://pan.baidu.com/s/1l_RjTP7aTwr57ahcwelTpA)); use NEU-CLS, not NEU-DET or NEU-CLS-64.

Please cite: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for
hot-rolled steel strip surface defects," Applied Surface Science, vol. 285, pp. 858-864, 2013.

### 4. Trained models

The 15 models used for the test results are in `runs\` (`best.pt` and `meta.json` in each folder),
so there is nothing extra to download. Do not rename the folders.
The seed study's B and C models for seed 45 are included too (`B_s45_c0660383`,
`C_lam0.5_s45_877e7fcd`); the other seed-study models were removed after testing to save space.

| Condition | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| A | `A_s42_91121ff2` | `A_s43_1cf59884` | `A_s44_f5e28c53` |
| B | `B_s42_d7aa99c6` | `B_s43_7ad72f24` | `B_s44_86b68c87` |
| C (λ=0.5) | `C_lam0.5_s42_77e9d32f` | `C_lam0.5_s43_95684a34` | `C_lam0.5_s44_6241a3ec` |
| C2 (λ=0.5) | `C2_lam0.5_s42_96634b99` | `C2_lam0.5_s43_7f730e1e` | `C2_lam0.5_s44_159743c7` |
| D | `D_s42_19b3c6eb` | `D_s43_a4b4a47a` | `D_s44_5c17ee5b` |

### 5. Test one image

```powershell
python -m neu.predict --image data\NEU-CLS\Cr_1.bmp --run runs\D_s42_19b3c6eb
```

It prints the six classes with their probabilities. File prefixes give the true class:
`Cr` crazing, `In` inclusion, `Pa` patches, `PS` pitted surface, `RS` rolled-in scale, `Sc` scratches.
For a fair check use images marked `test` in `manifests\split.csv`; the others were seen in training
or validation.

### Test by clicking (no commands per image)

```powershell
python app.py
```

A window opens. Press **Choose image** to see the predicted defect and the probability of each class
(model D, seed 42).

### 6. Reproduce the test-set results (needs all 15 models)

```powershell
python -m neu.predict
```
```powershell
python -m neu.evaluate
```

This is slow on a CPU. `evaluate` rewrites the tables in `results\`; small differences from the
GPU numbers are possible.

## Train again from scratch (GPU needed)

Install the CUDA build of torch from pytorch.org, move both `results\` and `runs\` aside (otherwise the finished runs are
skipped), then:

```powershell
python -m neu.run_all A
python -m neu.filter_select
python -m neu.run_all B C C2 D
python -m neu.select
python -m neu.predict
python -m neu.evaluate
python -m neu.figures
```

This is 27 runs of 30 epochs. `notebooks/kaggle_run.ipynb` runs the same steps on Kaggle.
The data split in `manifests/split.csv` is frozen; do not regenerate it.

## Limitations

- All conditions reach 1.000 on clean test images, so clean accuracy cannot separate them.
- Noise results vary between seeds; the bootstrap intervals cover test-image sampling only.
- Research code for a controlled comparison, not a production inspection system.
