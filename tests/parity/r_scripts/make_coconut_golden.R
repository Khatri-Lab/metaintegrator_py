# Golden outputs for the COCONUT parity test.
#
# Reads every case folder in tests/parity/data/coconut/inputs/, runs
# R COCONUT on it and writes R's results to
# tests/parity/data/coconut/expected/. tests/parity/test_coconut_parity.py
# then compares the Python port in src/coconut/coconut.py against these
# files.
#
# Usage, from the repository root:
#
#   Rscript tests/parity/r_scripts/make_coconut_golden.R
#
# Needs R 4.1 or newer, limma (Bioconductor) and COCONUT. There are two
# ways to provide COCONUT:
#
#   1. Install the CRAN package: install.packages("COCONUT").
#      The script uses it when it is installed.
#   2. Otherwise, set the environment variable COCONUT_R to the path of
#      a COCONUT.R source file. The script sources it:
#
#        COCONUT_R=/path/to/COCONUT.R Rscript tests/parity/r_scripts/make_coconut_golden.R
#
# The script stops with a message if neither works. No R COCONUT code is
# copied into this repository. COCONUT has its own license.
#
# For each case it writes:
#
#   expected/<case>/<dataset>_control.csv  corrected controls (genes x samples)
#   expected/<case>/<dataset>_disease.csv  corrected disease samples
#   expected/<case>/gamma_star.csv         gamma.star, one row per batch
#   expected/versions.txt                  R, limma and COCONUT versions
#
# A dataset without controls (or without disease samples) gets no file
# for that side. If R COCONUT stops on a case, the script reports it,
# leaves that case out of expected/, runs the other cases and exits with
# status 1. Every number is written with 17 significant digits,
# which is enough to read back the exact double. write.csv() alone
# keeps only 15.
#
# Genes are passed to COCONUT as data frames, not matrices. With
# byPlatform = TRUE, COCONUT reorders the columns with
# `commonGenes[index]`. That works on a data frame and fails on a matrix.

suppressPackageStartupMessages(library(limma))

if (requireNamespace("COCONUT", quietly = TRUE)) {
  suppressPackageStartupMessages(library(COCONUT))
  coconut_source <- sprintf("COCONUT package %s",
                            as.character(packageVersion("COCONUT")))
} else {
  coconut_file <- Sys.getenv("COCONUT_R")
  if (!nzchar(coconut_file) || !file.exists(coconut_file)) {
    stop(paste(
      "COCONUT is not available.",
      "Install it with install.packages(\"COCONUT\"),",
      "or set COCONUT_R to the path of a COCONUT.R source file."
    ))
  }
  source(coconut_file)
  coconut_source <- sprintf("COCONUT.R sourced from COCONUT_R (md5 %s)",
                            unname(tools::md5sum(coconut_file)))
}

root <- "tests/parity/data/coconut"
in_dir <- file.path(root, "inputs")
out_dir <- file.path(root, "expected")
if (!dir.exists(in_dir)) {
  stop("Run this script from the repository root. Missing: ", in_dir)
}
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# Write a numeric table with 17 significant digits.
write_exact <- function(x, path) {
  m <- as.matrix(x)
  out <- matrix(sprintf("%.17g", m), nrow = nrow(m), dimnames = dimnames(m))
  write.csv(out, path, quote = FALSE)
}

# Read one case folder into the GSEs list that COCONUT() takes.
read_case <- function(case_dir) {
  case <- read.csv(file.path(case_dir, "case.csv"), stringsAsFactors = FALSE)
  dataset_names <- strsplit(case$datasets[1], ";", fixed = TRUE)[[1]]
  gses <- lapply(dataset_names, function(name) {
    genes <- read.csv(file.path(case_dir, paste0(name, "_genes.csv")),
                      row.names = 1, check.names = FALSE)
    pheno <- read.csv(file.path(case_dir, paste0(name, "_pheno.csv")),
                      row.names = 1, check.names = FALSE,
                      stringsAsFactors = FALSE)
    stopifnot(identical(colnames(genes), rownames(pheno)))
    list(genes = genes, pheno = pheno)
  })
  names(gses) <- dataset_names
  list(by_platform = isTRUE(as.logical(case$by_platform[1])), gses = gses)
}

# Run one case and write its results. Returns nothing; stops on an error.
run_case <- function(case_name) {
  case <- read_case(file.path(in_dir, case_name))
  gses <- case$gses

  result <- COCONUT(GSEs = gses, control.0.col = "Control0",
                    byPlatform = case$by_platform, platformCol = "platform")

  case_out <- file.path(out_dir, case_name)
  unlink(case_out, recursive = TRUE)
  dir.create(case_out, recursive = TRUE)

  for (i in seq_along(gses)) {
    name <- names(gses)[i]
    control <- result$controlList$GSEs[[i]]$genes
    disease <- result$COCONUTList[[i]]$genes
    if (ncol(control) > 0) {
      write_exact(control, file.path(case_out, paste0(name, "_control.csv")))
    }
    if (ncol(disease) > 0) {
      write_exact(disease, file.path(case_out, paste0(name, "_disease.csv")))
    }
  }

  # Rows of gamma.star follow the factor levels of the batches, as in
  # .ComBatGetParamsNoCov(). By study the batches are 1, 2, ... and sort
  # as numbers. By platform they are the platform ids.
  gamma_star <- as.matrix(result$controlList$bayesParams$gamma.star)
  batch_names <- levels(as.factor(result$controlList$getPlatforms))
  common <- Reduce(intersect, lapply(gses, function(x) rownames(x$genes)))
  common <- common[!(common %in% c(NA, ""))]
  stopifnot(nrow(gamma_star) == length(batch_names),
            ncol(gamma_star) == length(common))
  if (is.null(colnames(gamma_star))) {
    colnames(gamma_star) <- common
  }
  stopifnot(identical(colnames(gamma_star), common))
  rownames(gamma_star) <- batch_names
  write_exact(gamma_star, file.path(case_out, "gamma_star.csv"))
}

# A case that fails is reported and skipped, so one run shows every
# failure. Its folder in expected/ is removed, and the parity test then
# fails on the missing case until the case is fixed or dropped.
cases <- sort(list.dirs(in_dir, full.names = FALSE, recursive = FALSE))
failed <- character(0)
for (case_name in cases) {
  cat(sprintf("\n=== %s\n", case_name))
  outcome <- tryCatch({
    run_case(case_name)
    NULL
  }, error = function(e) conditionMessage(e))
  if (!is.null(outcome)) {
    unlink(file.path(out_dir, case_name), recursive = TRUE)
    failed <- c(failed, case_name)
    message(sprintf("R COCONUT failed on case %s: %s", case_name, outcome))
  }
}

versions <- c(
  sprintf("R: %s", R.version.string),
  sprintf("limma: %s", as.character(packageVersion("limma"))),
  sprintf("COCONUT: %s", coconut_source)
)
writeLines(versions, file.path(out_dir, "versions.txt"))
cat(sprintf("\nWrote %d of %d cases to %s\n",
            length(cases) - length(failed), length(cases), out_dir))
cat(paste(versions, collapse = "\n"), "\n\n")
print(sessionInfo())

if (length(failed) > 0) {
  message(sprintf("\nFailed cases: %s", paste(failed, collapse = ", ")))
  quit(status = 1)
}
