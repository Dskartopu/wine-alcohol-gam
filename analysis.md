Which chemical properties predict the alcohol content of wine?
================
Doğa Selin Kartopu
May 2025 (cleaned up December 2026)

- [1. Data](#1-data)
- [2. Exploration](#2-exploration)
  - [Outliers](#outliers)
  - [Correlations between predictors](#correlations-between-predictors)
  - [Relationships with alcohol](#relationships-with-alcohol)
- [3. Modelling approach](#3-modelling-approach)
- [4. Results](#4-results)
  - [Predictive performance (10-fold
    cross-validation)](#predictive-performance-10-fold-cross-validation)
  - [Which predictors matter most?](#which-predictors-matter-most)
  - [Shape of the effects (white
    wine)](#shape-of-the-effects-white-wine)
  - [Model checks (white wine)](#model-checks-white-wine)
- [5. Conclusions](#5-conclusions)
- [Reference](#reference)

**Question:** Which chemical properties most strongly predict the
alcohol content of wine, and do red and white wines need separate
models?

This analysis was my part of a group project for the Statistical
Learning course (MSc Statistics and Data Science, Leiden University).
The group also predicted wine quality and colour; this repository covers
the alcohol-content models, which I built.

# 1. Data

The data are the *Vinho Verde* wine quality datasets (Cortez et al.,
2009), from the UCI Machine Learning Repository: 1,599 red and 4,898
white wines, each with 11 lab measurements. The files are downloaded
automatically the first time the analysis runs.

``` r
dir.create("data", showWarnings = FALSE)
uci <- "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/"
for (f in c("winequality-red.csv", "winequality-white.csv")) {
  path <- file.path("data", f)
  if (!file.exists(path)) download.file(paste0(uci, f), path, mode = "wb")
}

red   <- read.csv("data/winequality-red.csv",   sep = ";") |> mutate(type = "red")
white <- read.csv("data/winequality-white.csv", sep = ";") |> mutate(type = "white")
wines <- bind_rows(red, white)

# Quality is a separate outcome (experts' rating), so it is not used as a predictor
predictors <- setdiff(names(wines), c("alcohol", "quality", "type"))

wines |> count(type)
```

    ##    type    n
    ## 1   red 1599
    ## 2 white 4898

``` r
cat("Missing values:", sum(is.na(wines)), "\n")
```

    ## Missing values: 0

# 2. Exploration

## Outliers

Outliers were flagged with the 1.5 × IQR rule, separately for each wine
type. They were kept: with thousands of observations and a flexible
model, they are informative about the extremes rather than errors.

``` r
count_outliers <- function(x) {
  q <- quantile(x, c(0.25, 0.75))
  iqr <- diff(q)
  sum(x < q[1] - 1.5 * iqr | x > q[2] + 1.5 * iqr)
}

outliers <- wines |>
  group_by(type) |>
  summarise(across(all_of(predictors), count_outliers)) |>
  pivot_longer(-type, names_to = "variable", values_to = "outliers")

ggplot(outliers, aes(x = reorder(variable, -outliers), y = outliers, fill = type)) +
  geom_col(position = "dodge") +
  scale_fill_manual(values = wine_colours) +
  labs(title = "Outliers per variable (1.5 × IQR rule)",
       x = NULL, y = "Number of outliers", fill = "Wine type") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
```

![](figures/outliers-1.png)<!-- -->

## Correlations between predictors

``` r
cor_matrix <- cor(wines[, predictors])
corrplot(cor_matrix, method = "color", type = "upper", order = "hclust",
         tl.cex = 0.8, tl.col = "black", addCoef.col = "grey20",
         number.cex = 0.6)
```

![](figures/correlations-1.png)<!-- -->

``` r
# Pairs with |r| > 0.7
high <- which(abs(cor_matrix) > 0.7 & upper.tri(cor_matrix), arr.ind = TRUE)
data.frame(var1 = rownames(cor_matrix)[high[, 1]],
           var2 = colnames(cor_matrix)[high[, 2]],
           r    = round(cor_matrix[high], 2))
```

    ##                  var1                 var2    r
    ## 1 free.sulfur.dioxide total.sulfur.dioxide 0.72

## Relationships with alcohol

Most predictors relate to alcohol in a clearly non-linear way, which is
why a generalised additive model (GAM) is a good fit: it learns the
shape of each relationship from the data but stays interpretable, one
curve per predictor.

``` r
wines |>
  pivot_longer(all_of(predictors), names_to = "variable", values_to = "value") |>
  ggplot(aes(x = value, y = alcohol, colour = type)) +
  geom_point(alpha = 0.08, size = 0.6) +
  geom_smooth(method = "gam", formula = y ~ s(x), se = FALSE) +
  facet_wrap(~ variable, scales = "free_x") +
  scale_colour_manual(values = wine_colours) +
  labs(x = NULL, y = "Alcohol (%)", colour = "Wine type") +
  theme_minimal()
```

![](figures/relationships-1.png)<!-- -->

# 3. Modelling approach

For each dataset (red, white and both combined):

1.  Fit a GAM with a smooth term for every predictor, estimated with
    REML.
2.  Simplify it: a predictor whose smooth has an effective degree of
    freedom (EDF) below 1.5 is close to a straight line, so it enters
    linearly.
3.  Estimate performance on unseen wines with 10-fold cross-validation.
    Steps 1 and 2 are repeated inside every fold, so the term selection
    never sees the test wines.

``` r
# Steps 1-2: full smooth GAM, then linear terms where EDF < 1.5
fit_gam_auto <- function(data, vars = predictors, edf_cut = 1.5) {
  full <- gam(reformulate(paste0("s(", vars, ")"), "alcohol"),
              data = data, method = "REML")
  edf <- setNames(summary(full)$edf, vars)
  terms <- ifelse(edf < edf_cut, vars, paste0("s(", vars, ")"))
  gam(reformulate(terms, "alcohol"), data = data, method = "REML")
}

# Step 3: 10-fold cross-validation
cv_gam <- function(data, k = 10, seed = 31) {
  set.seed(seed)
  folds <- sample(rep(1:k, length.out = nrow(data)))
  pred <- numeric(nrow(data))
  for (i in 1:k) {
    fit <- fit_gam_auto(data[folds != i, ])
    pred[folds == i] <- predict(fit, newdata = data[folds == i, ])
  }
  obs <- data$alcohol
  tibble(RMSE = sqrt(mean((obs - pred)^2)),
         MAE  = mean(abs(obs - pred)),
         R2   = 1 - sum((obs - pred)^2) / sum((obs - mean(obs))^2))
}
```

``` r
datasets <- list(Red = red, White = white, Combined = wines)

models <- lapply(datasets, fit_gam_auto)
cv     <- bind_rows(lapply(datasets, cv_gam), .id = "Dataset")
```

# 4. Results

## Predictive performance (10-fold cross-validation)

``` r
cv |> mutate(across(where(is.numeric), \(x) round(x, 3))) |> knitr::kable()
```

| Dataset  |  RMSE |   MAE |    R2 |
|:---------|------:|------:|------:|
| Red      | 0.532 | 0.407 | 0.751 |
| White    | 0.357 | 0.269 | 0.916 |
| Combined | 0.465 | 0.347 | 0.848 |

On wines the models have not seen, they explain 92% of the variation in
alcohol content for white wine, 75% for red wine and 85% for both
combined. The best-performing model is the white one. The combined model
does not beat the best separate model, which suggests the chemistry
behind alcohol content differs by wine type.

## Which predictors matter most?

Importance is measured as the drop in deviance explained when a
predictor is removed and the model is refitted. A larger drop means the
other predictors cannot make up for it.

``` r
drop_one <- function(model, data) {
  base <- summary(model)$dev.expl
  labels <- attr(terms(model), "term.labels")
  sapply(predictors, function(v) {
    keep <- labels[!grepl(paste0("^(s\\()?", v, "\\)?$"), labels)]
    refit <- gam(reformulate(keep, "alcohol"), data = data, method = "REML")
    100 * (base - summary(refit)$dev.expl)
  })
}

importance <- bind_rows(
  lapply(names(models), function(n)
    tibble(Dataset = n, variable = predictors,
           drop = drop_one(models[[n]], datasets[[n]]))))

importance |>
  group_by(Dataset) |>
  slice_max(drop, n = 3) |>
  mutate(drop = round(drop, 1)) |>
  rename(`Deviance explained lost (% points)` = drop) |>
  knitr::kable()
```

| Dataset  | variable       | Deviance explained lost (% points) |
|:---------|:---------------|-----------------------------------:|
| Combined | density        |                               56.4 |
| Combined | residual.sugar |                               23.9 |
| Combined | fixed.acidity  |                               18.9 |
| Red      | density        |                               54.0 |
| Red      | fixed.acidity  |                               23.9 |
| Red      | pH             |                               22.3 |
| White    | density        |                               52.9 |
| White    | residual.sugar |                               25.5 |
| White    | fixed.acidity  |                               12.7 |

``` r
ggplot(importance, aes(x = drop, y = reorder(variable, drop))) +
  geom_col(fill = "grey40") +
  facet_wrap(~ Dataset) +
  labs(title = "Drop in deviance explained when each predictor is removed",
       x = "Percentage points", y = NULL) +
  theme_minimal()
```

![](figures/importance-plot-1.png)<!-- -->

## Shape of the effects (white wine)

Each panel shows how alcohol changes with one predictor while the others
are held constant. Shaded bands are 95% confidence intervals.

``` r
plot(models$White, pages = 1, shade = TRUE, seWithMean = TRUE, scale = 0)
```

![](figures/effects-white-1.png)<!-- -->

## Model checks (white wine)

``` r
par(mfrow = c(2, 2))
gam.check(models$White)
```

![](figures/diagnostics-white-1.png)<!-- -->

    ## 
    ## Method: REML   Optimizer: outer newton
    ## full convergence after 6 iterations.
    ## Gradient range [-0.0009772096,0.0004160423]
    ## (score 1839.53 & scale 0.1192506).
    ## Hessian positive definite, eigenvalue range [0.314956,2443.522].
    ## Model rank =  83 / 83 
    ## 
    ## Basis dimension (k) checking results. Low p-value (k-index<1) may
    ## indicate that k is too low, especially if edf is close to k'.
    ## 
    ##                           k'  edf k-index p-value    
    ## s(fixed.acidity)        9.00 6.96    0.77  <2e-16 ***
    ## s(volatile.acidity)     9.00 6.06    0.81  <2e-16 ***
    ## s(citric.acid)          9.00 6.00    0.77  <2e-16 ***
    ## s(residual.sugar)       9.00 7.74    0.75  <2e-16 ***
    ## s(free.sulfur.dioxide)  9.00 3.81    0.76  <2e-16 ***
    ## s(total.sulfur.dioxide) 9.00 4.36    0.80  <2e-16 ***
    ## s(density)              9.00 6.16    0.77  <2e-16 ***
    ## s(pH)                   9.00 5.57    0.78  <2e-16 ***
    ## s(sulphates)            9.00 3.41    0.80  <2e-16 ***
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

# 5. Conclusions

- Alcohol content can be predicted well from chemistry alone, especially
  for white wine.
- Red and white wines need separate models: the strongest predictors
  differ by type, and one combined model does not outperform them.
- GAMs captured the non-linear relationships while keeping each effect
  easy to plot and explain.

**Limitations.** All wines come from one Portuguese region, so the
results may not carry over to other regions. Density and residual sugar
are strongly related to alcohol through fermentation itself, which makes
them powerful but not very surprising predictors.

# Reference

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).
Modeling wine preferences by data mining from physicochemical
properties. *Decision Support Systems, 47*(4), 547–553. Data: UCI
Machine Learning Repository, Wine Quality dataset (CC BY 4.0).
