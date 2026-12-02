# Ethical AI Charter

Carried forward from the Module 1 Vision Document, Table 2.

| Principle | Commitment in this project |
|---|---|
| Fairness | Report every accuracy metric by store type, cluster and city, not only in total. |
| Transparency | Publish a datasheet for the data and a model card for each released model. |
| Accountability | Each model has a named owner. Planners may override a forecast, and the override and its reason are logged. |
| Privacy | Use aggregate store data only. Linking loyalty or card data later triggers a new review. |
| Human oversight | The model recommends and the planner decides. No order is released without planner review. |

## Fairness objectives
1. Forecast error does not differ materially across store types, clusters and cities.
2. Small or remote stores are not under-stocked because their history is short or noisy.
3. Any rule that cuts orders is checked against its effect on availability for each store group.

## The stockout spiral
A small store has a short, noisy history. A pooled model shrinks its forecast towards the
group mean, so the order is too small. The shelf empties, sales record as zero, and the next
model reads those zeros as weak demand. The fairness limit is a release gate for this reason,
not a report produced after launch.

## Oversight
Data and AI Review Board, chaired by the compliance officer, with the head of supply chain,
a data science lead and a store operations representative. It approves the datasheet and model
card before release, reviews the fairness report quarterly, and decides any change that alters
who receives stock.
