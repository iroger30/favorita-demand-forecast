# Datasheet: Kaggle Store Sales, Corporación Favorita

Template follows Gebru et al. (2021). Complete each section before the first release.

## Motivation
Public competition data used for an academic capstone on demand forecasting and replenishment.

## Composition
Daily unit sales by store and product family, 2013 to 2017. 54 stores, 33 families, 1,782 series.
Supporting files: promotions, daily oil price, holidays and events, store transactions, store metadata.
No personal data. Transactions are store-level counts, not individual baskets.

## Collection
Published by the competition organisers. Collection method not documented by the publisher. [verify]

## Preprocessing
Dates validated, store and family keys checked, suspected stockout days flagged by a run-length
test, promotion and holiday joins checked for leakage past the forecast origin.

## Known gaps
No margins, no waste cost, no stockout flag, no shelf capacity. Zero sales cannot be separated
from stockouts. The oil price is a proxy for the wider economy, not a causal driver.

## Uses
Replenishment forecasting only. Any other use requires a Review Board decision.

## Distribution and maintenance
Raw files are read only and hashed by DVC. Model artefacts and decision logs are kept two years.
