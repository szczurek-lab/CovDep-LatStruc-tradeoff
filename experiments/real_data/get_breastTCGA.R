# Export the breast TCGA training data from the mixOmics R package to csv.
# https://mixomics.org/mixdiablo/diablo-tcga-case-study/
#
# Usage (from experiments/real_data):
#   Rscript get_breastTCGA.R
# Writes data/BreastTCGA/{mirna,mrna,protein,subtype}.csv (150 samples).

if (!requireNamespace("mixOmics", quietly = TRUE)) {
  if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
  BiocManager::install("mixOmics")
}
library(mixOmics)
data(breast.TCGA)

out <- file.path("data", "BreastTCGA")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

train <- breast.TCGA$data.train
write.csv(train$mirna, file.path(out, "mirna.csv"))
write.csv(train$mrna, file.path(out, "mrna.csv"))
write.csv(train$protein, file.path(out, "protein.csv"))
write.csv(train$subtype, file.path(out, "subtype.csv"))
