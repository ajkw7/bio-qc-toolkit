# Reproducibility check: GSE900001

_Synthetic tumour vs normal expression profiling (demo data)_

Paper: A synthetic tumour signature (demo)  
Figure: Figure 2B

## Verdict

**PARTIALLY REPRODUCED: some stated claims match and some do not.**

Data: 1800 features x 16 samples (8 case, 8 control). Significant: 73.

Model: unpaired two-group comparison; test `welch`.

### Claim checks

| name | claimed | observed | passed | detail |
|---|---|---|---|---|
| n_significant | 102 | 73 | False | -28.4% vs claim (tolerance 5%) |
| n_up | 57 | 44 | False | -22.8% vs claim (tolerance 5%) |
| n_down | 45 | 29 | False | -35.6% vs claim (tolerance 5%) |
| top_genes | 8 | 8 | True | 8/8 claimed genes significant in the claimed direction |

### Likely explanation

- Changing `statistics.multiple_testing` from `BH` to `none` alone reproduces every claim.

- 34 of 2000 combinations of the unpinned choices reproduce every claim.

![headline figure](headline_figure.png)

## Ambiguity log

16 ambiguities logged; **5 changed the result materially** when varied (>10% change in significant genes or <0.8 overlap). Ranked: measured-consequential first, then by a-priori severity.

| id | severity | consequential | stage | param | message | resolution |
|---|---|---|---|---|---|---|
| 1 | high | True | methods | statistics.multiple_testing | Methods give a 'p <' threshold without saying whether p-values were adjusted for multiple testing. | Defaulted to BH-adjusted p-values; unadjusted p is explored in the sensitivity run. |
| 13 | high | True | groups | statistics.paired_by | Samples can be paired by ['patient'], but the methods do not say whether the analysis was paired. | Ran unpaired. Paired is explored in the sensitivity run. |
| 2 | medium | True | methods | statistics.test | Methods say 't-test' without saying Student (equal variance) or Welch. | Defaulted to Welch; Student is explored in the sensitivity run. |
| 4 | medium | True | methods | preprocessing.filter | The methods do not state preprocessing.filter. | Defaulted to 'none'. |
| 6 | low | True | methods | statistics.alpha | statistics.alpha is not in the spec; inferred 0.05 from the text ("p < 0.05"). | Used the inferred value. Confirm it, or pin it in the spec to stop it being varied. |
| 8 | high |  | load |  | GSE900001 has samples on several platforms ({'GPL900': 20, 'GPL901': 1}); the paper does not say which one feeds the figure. | Used GPL900 (the most common one). |
| 9 | medium |  | groups |  | 4 of 20 samples are in neither group (values in 'tissue': ['adjacent']). | Excluded them: ['GSM9017', 'GSM9018', 'GSM9019', 'GSM9020']. If the paper used them (e.g. as a third arm or for normalisation), the comparison will differ. |
| 11 | medium |  | load |  | 20 probes map to more than one gene (e.g. 'A /// B'). | Assigned each such probe to its first listed gene. |
| 14 | medium |  | preprocess | preprocessing.log_transform | The spec does not say whether values are already log-scale (observed range -2.63 to 15.37). | Inferred already log-scale: no transform. |
| 10 | low |  | load |  | 30 of 2120 probes have no gene symbol. | Dropped them. |
| 12 | low |  | load | preprocessing.gene_column | 4 probes carry gene symbols that were rewritten to current names (e.g. ['1-Dec -> DELEC1', '1-Mar -> MARCHF1', '2-Sep -> SEPTIN2']). | Used the rewritten symbols. Spreadsheet-mangled symbols (1-Sep) and old family names (SEPT2) otherwise fail to match the paper's gene list. |
| 15 | low |  | figure | figure.volcano_y | Volcano y-axis: the paper does not say whether it plots raw or adjusted p-values. | Plotted adjusted p-values (matches the significance call). |
| 16 | low |  | compare |  | Direction of fold change is not defined in the methods. | Computed log2FC = mean(case) - mean(control). |
| 3 | high | False | methods | preprocessing.normalization | The methods do not state preprocessing.normalization. | Defaulted to 'none'. |
| 5 | medium | False | methods | preprocessing.probe_collapse | The methods do not state preprocessing.probe_collapse. | Defaulted to 'max_mean'. |
| 7 | low | False | methods | statistics.lfc_threshold | statistics.lfc_threshold is not in the spec; inferred 1.0 from the text ("fold change > 2"). | Used the inferred value. Confirm it, or pin it in the spec to stop it being varied. |


## Sensitivity: one choice at a time

Each row changes one unpinned choice from the baseline and re-runs everything.

| param | baseline | value | n_sig | rel_change_n_sig | jaccard | claims_passed | claims_total | reproduces |
|---|---|---|---|---|---|---|---|---|
| preprocessing.normalization | none | quantile | 76 | +4% | 0.94 | 1 | 4 | False |
| preprocessing.normalization | none | median | 76 | +4% | 0.94 | 1 | 4 | False |
| preprocessing.filter | none | low_expression | 61 | -16% | 0.84 | 1 | 4 | False |
| preprocessing.probe_collapse | max_mean | mean | 76 | +4% | 0.96 | 1 | 4 | False |
| preprocessing.probe_collapse | max_mean | median | 76 | +4% | 0.96 | 1 | 4 | False |
| preprocessing.probe_collapse | max_mean | first | 73 | +0% | 1.00 | 1 | 4 | False |
| statistics.test | welch | student | 74 | +1% | 0.99 | 1 | 4 | False |
| statistics.test | welch | limma_like | 80 | +10% | 0.91 | 1 | 4 | False |
| statistics.test | welch | mannwhitney | 52 | -29% | 0.71 | 1 | 4 | False |
| statistics.multiple_testing | BH | bonferroni | 26 | -64% | 0.36 | 1 | 4 | False |
| statistics.multiple_testing | BH | none | 102 | +40% | 0.72 | 4 | 4 | True |
| statistics.lfc_threshold | 1.00 | 0.00 | 79 | +8% | 0.92 | 1 | 4 | False |
| statistics.lfc_threshold | 1.00 | 0.58 | 79 | +8% | 0.92 | 1 | 4 | False |
| statistics.alpha | 0.05 | 0.01 | 55 | -25% | 0.75 | 1 | 4 | False |
| statistics.paired_by | none | patient | 73 | +0% | 0.78 | 1 | 4 | False |


## Which choices the claims need

34 of 2000 combinations of the unpinned choices reproduce every claim (1.7%). Claims quoted with a tolerance are matched by chance by some combinations, so this is a hint, not proof of what the authors did.

No single choice stands out: the share of reproducing combinations is similar for every value. The stated claims are too loose to tell the choices apart; add more numbers from the paper (a gene list, exact counts) to the spec.


## Sample influence (leave one sample out)

16 re-runs. Significant genes ranged 61-71 (baseline 73); overlap with the baseline set: median Jaccard 0.86, worst 0.83. 0 removals changed the verdict (count claims with tight tolerances flip easily). 15 of 73 baseline hits were lost in more than 10% of re-runs.

No single sample drives the result.

| removed | n_removed | n_sig | jaccard | verdict | claims_passed |
|---|---|---|---|---|---|
| GSM9001 | 1 | 64 | 0.83 | PARTIAL | 1 |
| GSM9002 | 1 | 66 | 0.83 | PARTIAL | 1 |
| GSM9012 | 1 | 66 | 0.83 | PARTIAL | 1 |
| GSM9016 | 1 | 61 | 0.84 | PARTIAL | 1 |
| GSM9004 | 1 | 66 | 0.85 | PARTIAL | 1 |
| GSM9013 | 1 | 66 | 0.85 | PARTIAL | 1 |
| GSM9006 | 1 | 70 | 0.86 | PARTIAL | 1 |
| GSM9014 | 1 | 63 | 0.86 | PARTIAL | 1 |


## Resolved configuration

| parameter | value | from |
|---|---|---|
| preprocessing.log_transform | auto | default |
| preprocessing.normalization | none | default |
| preprocessing.filter | none | default |
| preprocessing.probe_collapse | max_mean | default |
| preprocessing.gene_column |  | default |
| statistics.test | welch | default |
| statistics.multiple_testing | BH | default |
| statistics.alpha | 0.05 | methods_text |
| statistics.lfc_threshold | 1 | methods_text |
| statistics.paired_by | none | default |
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
