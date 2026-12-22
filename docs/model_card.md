# Model card: simulated resale price regressor

## Intended use

Portfolio demonstration of a reproducible tabular regression workflow and its Streamlit interface.

## Not intended for

Real valuations, listing recommendations, customer decisions, credit, insurance, warranty, dealer inventory, or any Yamaha business decision.

## Data

10,000 generated rows from a deterministic simulation. No company records, customer records, dealer transactions, or scraped listings are used.

## Target and inputs

- Target: `resale_price_inr`
- Inputs: model label, segment, state, city tier, listing month, engine size, model year, age, odometer, ownership count, claimed mileage, condition, insurance, service-history category, and assumed original price.
- `listed_price_inr`, `days_to_sell`, listing ID, and target are excluded from model inputs.

## Evaluation

Chronological 80/20 split. See `reports/metrics.json` after running the pipeline. Scores only measure agreement with the generated outcomes.

## Risks and limitations

The simulated data embeds fixed assumptions and may create overly clean relationships. Region factors, prices, model names, condition, and usage do not reflect verified market evidence. Results should not be generalized to real motorcycles or people.
