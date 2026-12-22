# Methodology

## Workflow

1. Generate a deterministic 10,000-row synthetic CSV.
2. Derive `listing_month` from the date.
3. Sort rows by listing date; use the first 80% for training and the latest 20% for the holdout.
4. Impute numeric and categorical values inside a scikit-learn pipeline.
5. One-hot encode categories and train an Extra Trees regressor.
6. Report MAE, RMSE, R², and WAPE; export predictions and tree feature importances.

## Why temporal holdout

A random split can mix near-identical time slices across train and test. Holding out the later portion makes the demonstration closer to a forward-looking workflow. It does not fix the more important limitation: both partitions come from the same synthetic generator.

## Interpretation

Metrics answer whether a model approximates this generator. They do not show that the features are complete, the assumptions are realistic, or the model will estimate market prices accurately. Tree importances describe how this fitted estimator uses simulated columns; they are not causal effects.
