# Data anonymisation plan

## What personal data this project actually touches

The sales files hold none. Stores are identified by number, products by family, and
`transactions.csv` counts baskets rather than naming shoppers. The one place a person
appears is the override log, where a planner signs the decision to change an order.

That makes this plan narrower and more useful than a general statement about privacy:
there is exactly one table to protect, and one future event that would change the picture.

## Identifiers and treatment

| Field | Type | Treatment | Why |
|---|---|---|---|
| `planner_name` | Direct identifier | Replaced by `planner_id`, a salted HMAC-SHA256 token | Overrides must stay linkable to study patterns, so a hash is right and deletion is not |
| `planner_email` | Direct identifier | Dropped | No analytical use |
| `planner_phone` | Direct identifier | Dropped | No analytical use |
| `reason` | Free text | Kept, restricted to a controlled vocabulary at entry | Free text is where names leak back in |
| `store_nbr`, `family`, `timestamp` | Quasi-identifiers | Kept | Needed for analysis. See the residual risk below |

## How the pseudonym works

`planner_id = HMAC-SHA256(salt, planner_name)[:12]`. The salt sits in the secret manager
and is supplied through the `ANON_SALT` environment variable. The same planner gives the
same token across runs, so behaviour can be studied, and the token does not reverse
without the salt. Rotating the salt breaks the link deliberately, which is the control to
use when the analysis no longer needs continuity.

## The gate

`assert_no_pii` runs before the processed table is written. It scans column names and
values for names, emails and telephone patterns, and stops the run if any appear. A
pipeline that merely intends to exclude personal data will one day include it.

## Residual risk, stated plainly

Pseudonymisation is not anonymisation. A planner who works one store and overrides rarely
could be identified from the store, the date and the pattern alone. The controls are
access rather than mathematics: the pseudonymised log is restricted to the data science
team, and the original is restricted to compliance and the CHRO.

## The trigger

If loyalty or card data is ever joined, this plan is no longer adequate. That change
requires a data protection impact assessment, a legal review and a Review Board decision
before a single row is linked, as the Module 1 charter requires.
