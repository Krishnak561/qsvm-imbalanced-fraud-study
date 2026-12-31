# Quantum Kernels under Extreme Class Imbalance

A leakage-free study of bandwidth-tuned Fidelity Quantum Kernels (FQK), Projected Quantum Kernels (PQK), exponential concentration, and resampling geometry on financial fraud detection.

## Research Question

Under extreme class imbalance (~0.17% positive rate) and scarce labeled training data, how do input bandwidth scaling ($\alpha$), 1-qubit kernel projection (PQK), and resampling (SMOTE vs. class weighting) affect quantum kernel generalization compared with tuned classical baselines? Which kernel-level diagnostics account for those results?

## Key Findings

1. At $n = 4$ qubits on an unaltered ~0.17% fraud test set, untuned FQK ($\alpha = 1.0$) gets ROC-AUC = 0.9612, tied for highest overall. Its PR-AUC drops to 0.4190, and Recall@Precision=0.80 falls to 0.1112. ROC-AUC hides that collapse; PR-AUC catches it.
2. Scaling inputs by $\alpha = 0.10$ raises FQK PR-AUC from 0.4190 to 0.7566 ($\pm 0.0366$) and increases Recall@P80 7$\times$ (0.1112 to 0.7796). Centered Kernel-Target Alignment (KTA) rises from 0.4892 to 0.7124. Untuned PQK ($\alpha = 1.0$) degrades further at $n = 8$ qubits (PR-AUC = 0.045) as deep full entanglement drives 1-qubit reduced density matrices toward maximally mixed states.
3. Across all six models (FQK, PQK, RBF SVM, Poly SVM, Logistic Regression, HistGradientBoosting), `class_weight='balanced'` matches or slightly outperforms train-only SMOTE within overlapping 95% confidence intervals. Class weighting also skips nearly doubling $N_{\text{train}}$ and avoids ~2.9$\times$ kernel matrix overhead.
4. In the few-shot regime ($N \in [50, 1000]$), kernel methods beat gradient boosted trees at extreme scarcity ($N = 50$: PR-AUC $>0.70$ vs. $\sim 0.24$ for HistGB). Tuned FQK posts the highest mean PR-AUC (0.74–0.76 vs. 0.71–0.72 for tuned RBF SVM), though overlapping 95% CIs indicate parity under proper bandwidth tuning rather than quantum advantage. Untuned FQK also has the largest geometric difference ($g_{CQ} = 81.88$) alongside the worst PR-AUC; large $g_{CQ}$ without label alignment (KTA) degrades generalization.

## Summary Results (Stage 2, $n = 4$ Qubits, Class-Weighted, 10 Seeds)

Evaluated on unaltered stratified test splits (~0.17% fraud prevalence). Hyperparameters (`C`, `gamma`, `alpha`) were tuned on validation PR-AUC only.

| Model | Test PR-AUC (Mean $\pm$ Std) | Test ROC-AUC | Recall @ P=0.80 | Off-Diag $\mathrm{Var}(K)$ | Centered KTA | Geometric Diff. $g_{CQ}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FQK (Tuned $\alpha$)** | **0.7566 $\pm$ 0.0366** | 0.9581 | **0.7796** | 0.0661 | **0.7124** | 32.07 |
| **RBF SVM (Tuned)** | 0.7200 $\pm$ 0.0485 | 0.9584 | 0.7184 | 0.0576 | 0.6553 | 1.00 |
| **PQK (Tuned)** | 0.6989 $\pm$ 0.0548 | **0.9612** | 0.7684 | 0.0397 | 0.4836 | 17.31 |
| **FQK (Untuned $\alpha=1.0$)** | 0.4190 $\pm$ 0.0998 | **0.9612** | 0.1112 | 0.1066 | 0.4892 | 81.88 |

## Methodology

Stratified Train, Validation, and Test splits happen before any preprocessing. `SelectKBest(f_classif)` and `MinMaxScaler((0, pi))` are fit on the training pool only. Validation and Test stay untouched at the natural ~0.17% fraud rate.

Kernel evaluation uses an exact batched NumPy simulator for `ZZFeatureMap` (`entanglement='full'`), verified against Qiskit `Statevector` to $< 10^{-12}$ error. A single cached statevector pass computes both FQK ($|\langle \psi(x_i) | \psi(x_j) \rangle|^2$) and 1-qubit PQK (an RBF kernel over concatenated Bloch vectors $(\langle X_k \rangle, \langle Y_k \rangle, \langle Z_k \rangle)$).

The experiment runs in three stages:

1. Stage 1 (Resampling): Class-weighted vs. train-only SMOTE across 6 models ($n = 4, N_{\text{train}} = 400$).
2. Stage 2 (Concentration and bandwidth): Qubit sweep ($n \in \{2, 4, 6, 8\}$) $\times$ bandwidth sweep ($\alpha \in [0.1, 1.0]$), plus a circuit depth sweep (`reps` $\in \{1, 2, 3\}$ at $n = 6$).
3. Stage 3 (Few-shot learning curves): Training subset scaling ($N \in \{50, 100, 200, 500, 1000\}$) and geometric difference $g_{CQ}$.

### Key Figures (`results_qsvm_study/`)

- `fig1_concentration_rescue.png`: Test PR-AUC and off-diagonal kernel variance vs. qubit count ($n = 2 \to 8$).
- `fig2_bandwidth_sensitivity.png`: Heatmaps of FQK and PQK PR-AUC across qubits and bandwidth $\alpha$.
- `fig3_smote_vs_classweight.png`: Class-weighted vs. train-only SMOTE across all 6 models (95% CI).
- `fig4_learning_curve_geometry.png`: Few-shot PR-AUC learning curves ($N = 50 \to 1000$) and $g_{CQ}$ vs. RBF SVM.

## Reproducibility

```bash
pip install kagglehub scikit-learn imbalanced-learn scipy numpy pandas matplotlib seaborn

![Concentration and Rescue](results_qsvm_study/fig1_concentration_rescue.png)
![Bandwidth Sensitivity](results_qsvm_study/fig2_bandwidth_sensitivity.png)
![SMOTE vs Class-Weighting](results_qsvm_study/fig3_smote_vs_classweight.png)
![Few-Shot Learning Curves and Geometric Difference](results_qsvm_study/fig4_learning_curve_geometry.png)
