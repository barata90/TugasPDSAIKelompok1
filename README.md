# Separating Algorithm Effects from Dataset Effects: A Leakage-Free Method-Swap Benchmark of Machine Learning and Deep Learning Pipelines for ATR-FTIR Adulteration Detection

Final project of Group 1 for the course *Pemrograman Data Sains untuk Kecerdasan Buatan* (PDSAI), Universitas Syiah Kuala.

**Authors:** Amrin Barata and Khaidir Hasan, Faculty of Mathematics and Natural Sciences, Universitas Syiah Kuala, Banda Aceh, Indonesia.

- **Paper (PDF):** [Paper Kelompok1 MethodSwap ATR-FTIR.pdf](Paper%20Kelompok1%20MethodSwap%20ATR-FTIR.pdf)
- **Processing notebook:** [Notebook Pengolahan](Notebook%20Pengolahan)
- **Full outputs (tables, figures, workbook):** [(Output Pengolahan) swap_outputs_FULL](%28Output%20Pengolahan%29%20swap_outputs_FULL)
<!-- Presentation video: add the YouTube link on the next line after uploading -->
<!-- - **Presentation video:** https://youtu.be/rE3WWTcJyaM -->

## What this project does

Two 2026 studies apply machine learning to ATR-FTIR spectra for adulteration detection, with opposite designs and on different data:

| | Article A (Framework A) | Article B (Framework B) |
|---|---|---|
| Reference | Sufriadi et al., *Microchemical Journal* 227, 118756 (2026), [doi:10.1016/j.microc.2026.118756](https://doi.org/10.1016/j.microc.2026.118756) | Batayhi et al., *Foods* 15(17), 2949 (2026), [doi:10.3390/foods15172949](https://doi.org/10.3390/foods15172949) |
| Data | Patchouli oil with gurjun balsam (P-GBO), castor (P-CO) or palm oil (P-PMO) | Olive oil + sunflower oil (B-oil), coffee + malt flour (B-coffee), orange + apple juice (B-juice) |
| Design | Binary classification: 6 preprocessing options x 2 spectral domains, LR / kNN / RF / GB | Regression of the authentic fraction, then a threshold: PLS, SVR, RF, MLP, 1D-CNN, KAN |

Because each framework was only tested on its own data, a difference in reported scores mixes the algorithm with the dataset and the validation protocol. We **swap the methods** in a 2 x 2 design: both frameworks run on all six datasets under **identical group-stratified outer folds** (5 folds x 2 repeats, seed 42). Every preprocessing reference, scaler, PLS front-end, hyperparameter and detection threshold is fitted inside the training folds, and replicate spectra of one physical sample never cross a fold boundary.

## Main findings

- Framework A has the higher mean F1 on 4 of 6 datasets, but **none of the 18 family-level comparisons is significant** after Holm correction of the Nadeau-Bengio corrected t-test (smallest adjusted p = 0.271).
- Across 10 models the Friedman test is significant (F1: p = 0.030), yet the Nemenyi critical difference (5.53) separates only A:LR from B:SVR.
- The frameworks **fail in different ways**: Framework A keeps recall on unseen low adulteration levels (P-GBO: 0.75 vs 0.03), Framework B transfers better to an unseen adulterant (4 of 6 pairs), and a wavenumber shift of 2-4 channels is the most damaging perturbation for 9 of 12 pipelines.
- **Shortcut check:** 11 of the 15 most important wavenumbers (SHAP) of Framework A's GB model on P-GBO lie in the atmospheric CO2 band (2400-2280 cm-1); occluding that band at test time lowers F1 from 1.000 to 0.783.
- **Computational cost:** 840 model-fold fits, 556 min wall-clock with 4 workers (9.3 h) and 36.8 summed process-hours. The 1D-CNN costs about 660 times more than PLS per fold with no gain in accuracy.

![Best model of each framework per dataset](%28Output%20Pengolahan%29%20swap_outputs_FULL/figures/Fig03_best_A_vs_B.png)

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── CITATION.cff
├── Paper Kelompok1 MethodSwap ATR-FTIR.pdf      final paper (IEEE conference format)
├── Paper Kelompok1 LaTeX/                       paper source
│   ├── main.tex, refs.bib
│   ├── figs/                                    figures used in the paper (PDF)
│   └── scripts/make_figs.py, mean_spectra.json  regenerate the paper figures
├── Notebook Pengolahan/
│   └── (New)Tukar_Metode_FTIR_ML_Nilam_vs_Batayhi (rev).ipynb   full analysis
├── (Output Pengolahan) swap_outputs_FULL/
│   ├── swap_results_FULL.xlsx                   all result tables in one workbook
│   ├── tables/T00 ... T21 (.csv)                every number reported in the paper
│   └── figures/Fig01 ... Fig16 (.png)           notebook figures
└── Artikel A dan B (Paper) Yang diperbandingkan metodenya/   the two compared articles
```

### Output tables

| Table | Content |
|---|---|
| T00, T00b | Dataset summary and fold check (groups per test fold) |
| T01 | Metrics and run time for every model and outer fold (840 records) |
| T02, T03 | Mean and SD of detection and quantification metrics per model and dataset |
| T04, T05 | Best model per framework for detection and quantification |
| T06, T07 | Corrected resampled t-tests with Holm correction; Friedman and Nemenyi |
| T08, T09 | Native reproductions: Article A heatmap and Article B grouped hold-out |
| T10 | Representative pipelines frozen for the stress tests |
| T11-T17b | Stress tests R1-R7 (bootstrap CI, permutation, low levels, domain shift, cross-preprocessing, repeated hold-out, perturbation) |
| T18, T19 | Region occlusion and SHAP top-15 wavenumbers |
| T20, T21 | Scoreboard over 17 criteria per dataset |

## How to reproduce

### 1. Environment

Python 3.11 was used for the FULL run (scikit-learn 1.6.1, PyTorch 2.9.1, pykan 0.2.8).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first code cell of the notebook also checks these packages and installs any that are missing into the active kernel.

### 2. Data

- **Food data (Article B):** public under CC-BY-4.0 in [abdulhamidbatayhi123/kan-ftir-food-adulteration](https://github.com/abdulhamidbatayhi123/kan-ftir-food-adulteration). The notebook clones this repository automatically into `./kan-ftir-food-adulteration`, or you can point `SWAP_B_REPO` to an existing copy.
- **Patchouli data (Article A):** three Excel files (`20260328_Data_Adulteration_GBO.xlsx`, `20260328_Data_Adulteration_CO.xlsx`, `20260329_Data_Adulteration_PMO.xlsx`). They are not included in this repository. Place them next to the notebook or set `SWAP_DATA_P` to their folder.

### 3. Run the notebook

The run is controlled by environment variables set before Jupyter starts:

| Variable | Meaning | Default |
|---|---|---|
| `SWAP_MODE` | `TEST` (smoke test), `FAST` (small grids, 3 folds) or `FULL` (numbers in the paper) | `FULL` |
| `SWAP_JOBS` | number of parallel worker processes | number of CPU cores |
| `SWAP_CFG` | JSON overrides, for example `'{"R": 1}'` to run one repeat only | `{}` |
| `SWAP_DATA_P` | folder with the patchouli Excel files | `.` |
| `SWAP_B_REPO` | folder of the Article B repository | `./kan-ftir-food-adulteration` |

```bash
cd "Notebook Pengolahan"
SWAP_MODE=FAST SWAP_DATA_P=/path/to/patchouli/files jupyter lab
```

Results are written to `swap_outputs_<MODE>/` (tables, figures, workbook). Heavy steps are cached in `swap_outputs_<MODE>/cache/`, so an interrupted run resumes from the last finished fold. On a 4-core laptop the FULL main protocol took 9.3 h of wall-clock time; the stress tests come on top of that. Run `TEST` first to check the setup in a few minutes.

### 4. Regenerate the paper figures

From the repository root (reads the CSV tables of the FULL run, writes to `Paper Kelompok1 LaTeX/figs/`):

```bash
python "Paper Kelompok1 LaTeX/scripts/make_figs.py" .
```

### 5. Compile the paper

```bash
cd "Paper Kelompok1 LaTeX"
latexmk -pdf main.tex
```

The paper uses the standard `IEEEtran` class included in TeX Live. You can also upload the folder to Overleaf.

## Citation

If you use this repository, please cite the two compared articles and this work (see `CITATION.cff`):

1. E. Sufriadi, V. A.-A. Imran, L. Lelifajri, A. Barata, H. Sulthanah, I. Irvanizam and R. Idroes, "Interpretable machine learning and FT-IR spectroscopy for targeted patchouli oil adulteration detection," *Microchemical Journal*, vol. 227, 118756, 2026.
2. A. Batayhi, M. Özgölet and O. Sağdıç, "An interpretable Kolmogorov-Arnold network for FTIR detection and quantification of adulteration across diverse food matrices," *Foods*, vol. 15, no. 17, 2949, 2026.

Disclosure: Amrin Barata is a co-author of Article A. Both frameworks were evaluated with the same folds, selection rules and stress tests, and all code and outputs are public here.

## Data and licences

- The food datasets and the reference code of Framework B belong to Batayhi et al. (data CC-BY-4.0, code MIT).
- The patchouli datasets belong to the authors of Article A and are not redistributed here.
- The article PDFs remain under the terms of their publishers.

## Ringkasan (Bahasa Indonesia)

Repositori ini berisi tugas akhir Kelompok 1 mata kuliah PDSAI. Kita menukar metode dua artikel ATR-FTIR untuk deteksi adulterasi: Famili A (klasifikasi biner, minyak nilam) dan Famili B (regresi fraksi autentik lalu *threshold*, minyak zaitun, kopi, jus jeruk). Kedua famili dijalankan pada keenam dataset dengan *outer fold* berbasis grup yang identik, dan semua langkah *fitting* hanya memakai data latih. Hasilnya, perbedaan rata-rata kinerja deteksi kedua famili tidak signifikan setelah koreksi Holm. Perbedaan yang jelas muncul pada pola kegagalan (kadar rendah yang belum pernah dilihat dan adulteran baru), ketergantungan pada pita CO2 atmosfer, dan biaya komputasi. Paper lengkap ada di file PDF, sedangkan seluruh angka dapat ditelusuri ke tabel T00-T21.
