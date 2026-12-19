# Mapping the Potential for AI Substitution in Administrative Occupations

**Cloud-based big data analytics: comparing oblique decision trees and vector-leaf XGBoost with SHAP interpretation**

[Bahasa Indonesia](README.id.md)

This repository contains the code, derived data, and results for a manuscript on administrative occupations that artificial intelligence (AI) could replace. We read 486,901 O\*NET records, merge them with an AI occupational exposure index (AIOE), and classify 680 occupations into three exposure classes. The full pipeline runs on Google Colaboratory and finishes in 42 minutes.

**Author:** Matheus Rifaldy Yosafat Dada, Universitas Pembangunan Nasional "Veteran" Jawa Timur, Indonesia.

## Abstract

Generative AI now reaches the cognitive tasks of office workers, so organisations need occupation-level maps of substitution risk. We combine O\*NET task descriptors with the AIOE index of Felten et al. (2021) to build a cloud-based analytics pipeline. We compare an oblique decision tree (baseline) with a vector-leaf XGBoost (main model) and eight further classifiers, and we explain the predictions with SHAP. Vector-leaf XGBoost outperformed the oblique tree under 5 × 5 repeated cross-validation (macro F1 0.793 versus 0.725, *p* = 0.005). On the held-out test set the difference was not significant (McNemar *p* = 0.122). Ensemble, kernel, and linear models formed a statistically tied group. Low physical demands, e-mail intensity, and computer knowledge drove high exposure. The model placed 25 of 49 administrative occupations in the high-exposure zone.

## Key findings

| Finding | Result |
|---|---|
| Final data | 680 occupations, 93 task features, 49 administrative occupations (SOC 43) |
| H1: vector-leaf XGBoost vs. oblique tree (5 × 5 CV) | Macro F1 0.793 vs. 0.725 (*p* = 0.005); macro PR-AUC 0.872 vs. 0.694 (*p* < 0.001) |
| Held-out test set (n = 136) | Macro F1 0.765 vs. 0.700; McNemar test not significant (*p* = 0.122) |
| Ten-model comparison | Seven ensemble, kernel, and linear models performed on par; only the oblique tree differed from the top model (Holm-adjusted *p* = 0.016) |
| H2: SHAP drivers | Time spent bending or twisting, e-mail use, and computers and electronics knowledge |
| Risk map | 25 of 49 administrative occupations in the High zone, 5 in Medium, 19 in Low |
| Compute | 2,526.6 s (42.1 min) on Colab for 1,590 model fits; tables identical to the first run (maximum difference 3.3 × 10⁻¹⁶) |

## Research design

![Research flow and cloud computing environment](docs/gambar/G0_alur_penelitian.png)

The pipeline has five layers: acquisition, integration, storage, processing, and presentation. Google Drive stores raw data and outputs. A Google Colaboratory CPU runtime performs the processing. The data show the three classic big data traits. Volume reaches 486,901 records, variety spans six rating scales and two SOC versions, and veracity concerns 193 records (0.18%) that O\*NET flags for suppression.

## Data

| Component | Source | Size |
|---|---|---|
| Target | AIOE (Felten et al., 2021) | 774 occupations |
| Work context features | O\*NET Work Context (scales CX, CT) | 57 features |
| Knowledge features | O\*NET Knowledge (scale IM) | 33 features |
| Training features | O\*NET Training and Experience | 3 features |
| Leakage audit | O\*NET Abilities | 52 features (excluded from models) |

We cut AIOE into Low, Medium, and High classes with training-set quartiles (Q1 = −0.883, Q3 = 1.013). We excluded Abilities from the feature set because Felten et al. (2021) derive AIOE from Abilities. A ridge regression on Abilities explains 97.5% of AIOE variance, whereas the final feature set explains 88.6%.

The repository does **not** redistribute the raw O\*NET and AIOE files. Download them from their original sources (see *Reproduction*). The file `data/turunan/dataset_analisis.csv` holds the 680 × 93 feature matrix and the AIOE class, so readers can repeat the modelling step without the raw data.

## Methods

- **Design.** Quantitative comparative experiment. The oblique decision tree is the baseline, vector-leaf XGBoost is the main model, and eight classifiers serve as additional benchmarks.
- **Data split.** 80% training (544) and 20% test (136), stratified by AIOE quartile, random seed 42.
- **Tuning.** `RandomizedSearchCV` with at most 30 configurations, five-fold CV, and macro F1 as the criterion.
- **Evaluation.** Stratified 5 × 5 repeated CV with identical folds for all models, followed by one evaluation on the test set.
- **Metrics.** Macro F1 (primary), balanced accuracy, macro PR-AUC, one-vs-rest ROC-AUC, and the Matthews correlation coefficient (MCC).
- **Statistical tests.** Corrected resampled *t*-test and Wilcoxon signed-rank test (H1), exact McNemar test and 2,000-sample bootstrap (test set), Friedman test with Holm correction (ten models), and one-sided Mann-Whitney test (administrative versus other occupations).
- **Interpretation.** XGBoost's native TreeSHAP (`pred_contribs`), with rank stability measured by Kendall's τ across five folds.
- **Risk map.** Out-of-fold probability of the High class from five-fold CV on all 680 occupations. Zones: High (P ≥ 0.50), Medium (0.20 ≤ P < 0.50), Low (P < 0.20).

## Results

### Distribution of AIOE scores

Administrative occupations have a mean AIOE of 0.657, well above other occupations (−0.077; Mann-Whitney *p* = 2.3 × 10⁻⁶). Of the 49 administrative occupations, 24 fall in the High class.

![Distribution of AIOE scores](docs/gambar/G1_sebaran_AIOE.png)

### Performance of ten models

The table reports mean values over 5 × 5 repeated CV. The full table is in `hasil/tabel/T2b_kinerja_CV_5x5.csv`.

| Model | Macro F1 | Balanced accuracy | Macro PR-AUC | MCC |
|---|---|---|---|---|
| Standard XGBoost (one output per tree) | 0.798 ± 0.025 | 0.821 | 0.883 | 0.688 |
| Histogram gradient boosting | 0.798 ± 0.032 | 0.808 | 0.880 | 0.681 |
| RBF SVM | 0.797 ± 0.030 | 0.800 | 0.895 | 0.679 |
| Oblique random forest | 0.794 ± 0.026 | 0.792 | 0.892 | 0.673 |
| **Vector-leaf XGBoost** | **0.793 ± 0.030** | 0.815 | 0.872 | 0.679 |
| Random forest | 0.792 ± 0.033 | 0.810 | 0.885 | 0.675 |
| Multinomial logistic regression | 0.780 ± 0.028 | 0.807 | 0.887 | 0.664 |
| k-NN | 0.777 ± 0.035 | 0.785 | 0.823 | 0.648 |
| CART (axis-parallel tree) | 0.737 ± 0.033 | 0.756 | 0.684 | 0.589 |
| **Oblique decision tree** | **0.725 ± 0.034** | 0.746 | 0.694 | 0.573 |

![Macro F1 of ten models](docs/gambar/G2_perbandingan_model.png)

### Held-out test set

Vector-leaf XGBoost identified 32 of 34 High-class occupations (recall 0.941), while the oblique tree identified 30 (recall 0.882). Both models confused only adjacent classes.

![Confusion matrices on the test set](docs/gambar/G3_matriks_konfusi_uji.png)

![Precision-recall curve for the High class](docs/gambar/G4_kurva_PR_tinggi.png)

### Feature contributions (SHAP)

Occupations with low physical activity, seated work, intensive written communication, and strong computer and accounting knowledge are more likely to fall in the High class. The two top-ranked features keep the same rank in all five folds.

![SHAP values for the High class](docs/gambar/G6_SHAP_beeswarm_tinggi.png)

### Risk map of administrative occupations

The highest probabilities belong to payroll and timekeeping clerks (0.963), word processors and typists (0.951), and insurance claims and policy processing clerks (0.945). The full list of 49 occupations is in `hasil/tabel/T5_peta_risiko_admin.csv`.

![Out-of-fold probability of the High class for 49 administrative occupations](docs/gambar/G7_peta_risiko_admin.png)

## Repository structure

```
.
├── README.md                                # English
├── README.id.md                             # Bahasa Indonesia
├── kode/
│   ├── pipeline.py                          # data audit, modelling, tests, SHAP
│   ├── Colab_Analisis_Substitusi_AI.ipynb   # Google Colab notebook
│   └── requirements.txt                     # pinned library versions
├── data/turunan/dataset_analisis.csv        # 680 x 93 matrix with AIOE class
├── hasil/
│   ├── log_audit_dan_uji.json               # audit and test log
│   └── tabel/                               # tables T1 to T5 (CSV)
└── docs/gambar/                             # figures used in this README
```

## Reproduction

### Option 1: Google Colab

1. Upload `kode/Colab_Analisis_Substitusi_AI.ipynb` to Google Colab.
2. Place the raw data on Google Drive (step 1 of Option 2).
3. Run all cells. The notebook needs Python 3.12 or later and a CPU runtime.

### Option 2: local machine

1. Download the raw data.
   - AIOE: the data appendix of Felten, Raj, and Seamans (2021) in the [AIOE-Data/AIOE](https://github.com/AIOE-Data/AIOE) repository.
   - O\*NET: the O\*NET database from [onetcenter.org/database.html](https://www.onetcenter.org/database.html). The pipeline needs the Work Context, Knowledge, Training and Experience, and Abilities tables (`.xlsx` or `.txt`).
2. Install the libraries.

   ```bash
   pip install -r kode/requirements.txt
   ```

   The `treeple` 0.10.3 package requires scikit-learn 1.10.

3. Run the pipeline.

   ```bash
   python -I kode/pipeline.py --aioe AIOE_DataAppendix.xlsx --onet DIR_ONET --out DIR_RESULTS
   ```

   The `--n_iter` option sets the number of tuning configurations (default 30). The oblique random forest uses `bootstrap=False` because of a library version incompatibility.

A full run takes 42.1 minutes on a Colab CPU runtime. One run on the development machine took 576.7 seconds.

## Limitations

- AIOE and O\*NET describe United States occupations. Applying the results to Indonesia requires a mapping to ISCO and KBJI.
- AIOE predates the generative AI wave, so the ILO exposure index should serve as a robustness check.
- Ninety-two occupations (12%) dropped out because of differences between SOC 2010 and SOC 2018.
- The test set has only 136 occupations, which limits the power of the McNemar test.
- The study does not yet use the O\*NET Work Activities descriptors.
- Compute time depends on the resources that Google Colaboratory allocates.

## Data sources and key references

- Felten, E., Raj, M., & Seamans, R. (2021). Occupational, industry, and geographic exposure to artificial intelligence: A novel dataset and its potential uses. *Strategic Management Journal, 42*(12), 2195-2217. https://doi.org/10.1002/smj.3286
- National Center for O\*NET Development. *O\*NET Database*. Licensed under CC BY 4.0. https://www.onetcenter.org/database.html
- Viegelahn, C., et al. (2026). ILO brief on generative AI exposure in ASEAN. https://doi.org/10.54394/00034834
- Zhang, Z., & Jung, C. (2021). GBDT-MO: Gradient-boosted decision trees for multiple outputs. *IEEE Transactions on Neural Networks and Learning Systems, 32*(7), 3156-3167. https://doi.org/10.1109/TNNLS.2020.3009776

The manuscript lists all 54 references.

## Citation

Please cite the manuscript and this repository when you use the code or results. We will add the full reference after publication.

## License

The author has not yet chosen a license. Add a `LICENSE` file before making the repository public. The O\*NET and AIOE data keep the licenses of their original sources.
