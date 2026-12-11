# Reproducibility check: GSE900001

_Synthetic tumour vs normal expression profiling (demo data)_

Paper: A synthetic paired tumour signature (demo)  
Figure: Figure 3A

## Verdict

**REPRODUCED: every stated claim is matched within tolerance.**

Data: 1800 features x 16 samples (8 case, 8 control). Significant: 81.

Model: paired by `patient` (8 subjects); test `welch`.

### Claim checks

| name | claimed | observed | passed | detail |
|---|---|---|---|---|
| n_significant | 81 | 81 | True | exact |
| n_up | 48 | 48 | True | exact |
| n_down | 33 | 33 | True | exact |
| top_genes | 8 | 8 | True | 8/8 claimed genes significant in the claimed direction |

![headline figure](headline_figure.png)

## Ambiguity log

17 ambiguities logged; **7 changed the result materially** when varied (>10% change in significant genes or <0.8 overlap). Ranked: measured-consequential first, then by a-priori severity.

| id | severity | consequential | stage | param | message | resolution |
|---|---|---|---|---|---|---|
| 2 | high | True | methods | preprocessing.normalization | The methods do not state preprocessing.normalization. | Defaulted to 'none'. |
| 13 | high | True | groups | statistics.paired_by | The methods describe a paired analysis but the spec does not name the pairing field. Samples pair up by ['patient']. | Used 'patient' as the subject id (paired / subject-adjusted model). |
| 1 | medium | True | methods | statistics.test | Methods say 't-test' without saying Student (equal variance) or Welch. | Defaulted to Welch; Student is explored in the sensitivity run. |
| 3 | medium | True | methods | preprocessing.filter | The methods do not state preprocessing.filter. | Defaulted to 'none'. |
| 17 | medium | True | stability |  | The hit list is fragile to sample size: removing any one subject changes it (median Jaccard 0.65, n_sig range 47-72 against 81). Genes near the threshold are not stable. | Reported as is. Exact counts and borderline genes should not be expected to reproduce across small differences in the sample set. |
| 5 | low | True | methods | statistics.multiple_testing | statistics.multiple_testing is not in the spec; inferred 'BH' from the text ("Benjamini"). | Used the inferred value. Confirm it, or pin it in the spec to stop it being varied. |
| 6 | low | True | methods | statistics.alpha | statistics.alpha is not in the spec; inferred 0.05 from the text ("FDR < 0.05"). | Used the inferred value. Confirm it, or pin it in the spec to stop it being varied. |
| 8 | high |  | load |  | GSE900001 has samples on several platforms ({'GPL900': 20, 'GPL901': 1}); the paper does not say which one feeds the figure. | Used GPL900 (the most common one). |
| 9 | medium |  | groups |  | 4 of 20 samples are in neither group (values in 'tissue': ['adjacent']). | Excluded them: ['GSM9017', 'GSM9018', 'GSM9019', 'GSM9020']. If the paper used them (e.g. as a third arm or for normalisation), the comparison will differ. |
| 11 | medium |  | load |  | 20 probes map to more than one gene (e.g. 'A /// B'). | Assigned each such probe to its first listed gene. |
| 14 | medium |  | preprocess | preprocessing.log_transform | The spec does not say whether values are already log-scale (observed range -2.63 to 15.37). | Inferred already log-scale: no transform. |
| 10 | low |  | load |  | 30 of 2120 probes have no gene symbol. | Dropped them. |
| 12 | low |  | load | preprocessing.gene_column | 4 probes carry gene symbols that were rewritten to current names (e.g. ['1-Dec -> DELEC1', '1-Mar -> MARCHF1', '2-Sep -> SEPTIN2']). | Used the rewritten symbols. Spreadsheet-mangled symbols (1-Sep) and old family names (SEPT2) otherwise fail to match the paper's gene list. |
| 15 | low |  | figure | figure.volcano_y | Volcano y-axis: the paper does not say whether it plots raw or adjusted p-values. | Plotted adjusted p-values (matches the significance call). |
| 16 | low |  | compare |  | Direction of fold change is not defined in the methods. | Computed log2FC = mean(case) - mean(control) (covariate-adjusted case effect). |
| 4 | medium | False | methods | preprocessing.probe_collapse | The methods do not state preprocessing.probe_collapse. | Defaulted to 'max_mean'. |
| 7 | low | False | methods | statistics.lfc_threshold | statistics.lfc_threshold is not in the spec; inferred 0.585 from the text ("fold change > 1.5"). | Used the inferred value. Confirm it, or pin it in the spec to stop it being varied. |


## Sensitivity: one choice at a time

Each row changes one unpinned choice from the baseline and re-runs everything.

| param | baseline | value | n_sig | rel_change_n_sig | jaccard | claims_passed | claims_total | reproduces |
|---|---|---|---|---|---|---|---|---|
| preprocessing.normalization | none | quantile | 91 | +12% | 0.79 | 2 | 4 | False |
| preprocessing.normalization | none | median | 98 | +21% | 0.79 | 1 | 4 | False |
| preprocessing.filter | none | low_expression | 68 | -16% | 0.82 | 1 | 4 | False |
| preprocessing.probe_collapse | max_mean | mean | 86 | +6% | 0.92 | 2 | 4 | False |
| preprocessing.probe_collapse | max_mean | median | 86 | +6% | 0.92 | 2 | 4 | False |
| preprocessing.probe_collapse | max_mean | first | 81 | +0% | 1.00 | 4 | 4 | True |
| statistics.test | welch | student | 81 | +0% | 1.00 | 4 | 4 | True |
| statistics.test | welch | limma_like | 113 | +40% | 0.72 | 1 | 4 | False |
| statistics.test | welch | mannwhitney | 54 | -33% | 0.63 | 1 | 4 | False |
| statistics.multiple_testing | BH | bonferroni | 15 | -81% | 0.19 | 1 | 4 | False |
| statistics.multiple_testing | BH | none | 141 | +74% | 0.57 | 1 | 4 | False |
| statistics.lfc_threshold | 0.58 | 0.00 | 81 | +0% | 1.00 | 4 | 4 | True |
| statistics.lfc_threshold | 0.58 | 1.00 | 73 | -10% | 0.90 | 1 | 4 | False |
| statistics.alpha | 0.05 | 0.01 | 30 | -63% | 0.37 | 1 | 4 | False |
| statistics.paired_by | patient | none | 79 | -2% | 0.76 | 4 | 4 | True |


## Which choices the claims need

42 of 2000 combinations of the unpinned choices reproduce every claim (2.1%). Claims quoted with a tolerance are matched by chance by some combinations, so this is a hint, not proof of what the authors did.

No single choice stands out: the share of reproducing combinations is similar for every value. The stated claims are too loose to tell the choices apart; add more numbers from the paper (a gene list, exact counts) to the spec.


## Sample influence (leave one subject out)

8 re-runs. Significant genes ranged 47-72 (baseline 81); overlap with the baseline set: median Jaccard 0.65, worst 0.58. 8 removals changed the verdict (count claims with tight tolerances flip easily). 39 of 81 baseline hits were lost in more than 10% of re-runs.

Every removal changes the hit list noticeably: with this sample size, genes near the threshold are not stable.

| removed | n_removed | n_sig | jaccard | verdict | claims_passed |
|---|---|---|---|---|---|
| P01 | 2 | 47 | 0.58 | PARTIAL | 1 |
| P06 | 2 | 47 | 0.58 | PARTIAL | 1 |
| P07 | 2 | 47 | 0.58 | PARTIAL | 1 |
| P03 | 2 | 53 | 0.61 | PARTIAL | 1 |
| P04 | 2 | 56 | 0.69 | PARTIAL | 1 |
| P02 | 2 | 63 | 0.69 | PARTIAL | 1 |
| P08 | 2 | 64 | 0.73 | PARTIAL | 1 |
| P05 | 2 | 72 | 0.76 | PARTIAL | 2 |


## Resolved configuration

| parameter | value | from |
|---|---|---|
| preprocessing.log_transform | auto | default |
| preprocessing.normalization | none | default |
| preprocessing.filter | none | default |
| preprocessing.probe_collapse | max_mean | default |
| preprocessing.gene_column |  | default |
| statistics.test | welch | default |
| statistics.multiple_testing | BH | methods_text |
| statistics.alpha | 0.05 | methods_text |
| statistics.lfc_threshold | 0.585 | methods_text |
| statistics.paired_by | patient | methods_text |
| statistics.covariates | [] | default |
| figure.type | volcano | spec |
| figure.top_labels | 10 | default |
| figure.volcano_y | adjusted | default |


## Preprocessing steps

- start: 2120 probes x 16 samples

- normalisation: none

- collapsed 2120 probes to 1800 genes (max_mean)


## Samples

16 samples used. Case: GSM9001, GSM9002, GSM9003, GSM9004, GSM9005, GSM9006, GSM9007, GSM9008. Control: GSM9009, GSM9010, GSM9011, GSM9012, GSM9013, GSM9014, GSM9015, GSM9016.


## Diagnostics

![diagnostics](diagnostics.png)
