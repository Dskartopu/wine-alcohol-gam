# Predicting the alcohol content of wine from its chemistry

Which lab measurements best predict a wine's alcohol content, and do red and white wines need separate models? I answered this with **generalised additive models (GAMs)** in R on 6,497 Portuguese *Vinho Verde* wines.

**→ [Read the full analysis with code and figures](analysis.md)**

![Drop in deviance explained when each predictor is removed](figures/importance-plot-1.png)

## Key findings

- Chemistry alone predicts alcohol content well, especially for white wine. The cross-validated results are in [the analysis](analysis.md#predictive-performance-10-fold-cross-validation).
- Red and white wines need **separate models**: their strongest predictors differ, and a single combined model does not do better.
- GAMs capture the non-linear relationships but stay interpretable, with one curve per predictor.

## Approach

1. **Exploration:** outliers (1.5 × IQR rule), correlations between predictors, and the shape of each relationship with alcohol.
2. **Modelling:** a GAM with a smooth term for every predictor (REML). Predictors whose smooth is nearly a straight line (EDF < 1.5) are then entered linearly.
3. **Validation:** 10-fold cross-validation, with term selection repeated inside each fold so the test wines are never used to build the model.
4. **Interpretation:** predictor importance (drop in deviance explained when a predictor is removed), effect plots and model checks.

## Tools

R · mgcv · dplyr · tidyr · ggplot2 · corrplot · R Markdown

## Run it yourself

```r
install.packages(c("mgcv", "dplyr", "tidyr", "ggplot2", "corrplot", "rmarkdown"))
rmarkdown::render("analysis.Rmd")
```

The data download automatically from the UCI Machine Learning Repository on the first run.

## Context

Part of a group project for the Statistical Learning course in the MSc Statistics and Data Science at Leiden University (2025). The group also predicted wine quality and colour; I built the alcohol-content models shown here.

## Data

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems, 47*(4), 547–553. [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality), CC BY 4.0.
