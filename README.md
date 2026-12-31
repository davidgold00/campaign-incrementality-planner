# Campaign Incrementality Planner

**Who should receive an email when the business can contact only one in five eligible customers?**

The decision is not who is likely to shop. It is whose *additional* spend is most likely to justify contacting them, and which email should go to them. A customer who would have bought anyway is not evidence that an email caused a purchase.

Using Kevin Hillstrom's randomized 2008 email experiment, this project compares simple marketing rules with individualized estimates of incremental spend. It then creates an evidence-backed review packet with an explicit cost and gross-margin scenario. No email is sent.

## Result: retain the simple targeting rule

On 16,000 held-out customers, both policies allocate exactly 3,200 contacts.

| Policy frozen on validation | Estimated two-week spend per eligible customer | Estimated increment over no email |
|---|---:|---:|
| No email (reference) | $0.511 | $0 |
| Most recent customers, best global email | $0.938 | +$0.427 |
| Small histogram gradient-boosted uplift model | $0.629 | +$0.118 |

The trained model **did not beat the simpler rule**. Its estimated difference was **−$0.309 per eligible customer** (paired bootstrap 95% interval −$0.709 to +$0.032), below the predeclared +$0.10 and positive-interval gate. Unadjusted inverse propensity weighting also favors the simple rule (−$0.316); capping spend at the training 99.5th percentile gives −$0.109 on the different, capped-spend endpoint. Only 129 of 16,000 holdout records had nonzero spend; the maximum was $499. A few purchases can strongly affect the estimated value.

Keep the most-recent-customer rule as the historical comparison winner, not as a live recommendation. Against no email its increment is +$0.427 (normal 95% interval +$0.094 to +$0.760). This is an estimate of historical two-week spend, not actual margin, profit, repeat business or transfer to a modern retailer. The alternative model should remain experimental.

[Full aggregate results](results/benchmark.json) | [Optional review assistant](review.py) | [Evaluation protocol](PROTOCOL.md)

## Try it

Python 3.12, no API key. The checked-in aggregate benchmark makes the decision review immediately reproducible; no raw customer data included.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
make demo
```

The demo sets *assumed* gross margin of 40% and email cost of $0.05/contact. Its decision packet returns the selected policy, uncertainty, break-even email cost, and evidence references. With these purely illustrative assumptions estimated net contribution is $0.161 per eligible customer, normal interval $0.028 to $0.294; estimated break-even $0.854/contact. These are hypothetical calculations, not observed profit. Changing inputs can lead the tool to withhold even a pilot recommendation.

```sh
python review.py --margin 0.20 --cost-per-contact 0.30
make replay
```

The second command downloads the exact real dataset, validates the fingerprint, runs the frozen split, saves the aggregate replay, and prints the comparison.

## Decision workflow

1. **Randomized evidence:** compare observed outcomes across Men's, Women's and no-email groups with known assignment probabilities. The outcome is dollars spent in the next two weeks.
2. **Simple and ML policies:** rank customers by recency, past spend, product affinity, a shrunken segment estimate or arm-specific ML outcome estimates. Choose the best simple policy and challenger on validation only.
3. **Equal capacity:** for each policy, allocate 20% of eligible customers; choose either email, otherwise no email.
4. **Evaluate:** use paired doubly-robust and inverse propensity estimates on the same untouched test partition. Require both meaningful benefit and uncertainty support.
5. **Review assistant:** calculate net scenarios from user-entered assumptions, retain the simpler policy if the ML gate fails, show weakly supported segment evidence and leave the final decision to a human. A local optional language model selects citation IDs; deterministic code rejects invented or incomplete citations, and a server failure causes abstention.

Optional local Ollama installation and already-installed model:

```sh
python review.py --margin 0.40 --cost-per-contact 0.05 --model qwen2.5:3b
```

The optional model cannot change the decision gate or the economic calculations, and only receives aggregate evidence. No model-side extraction accuracy or human time savings have been demonstrated. The offline workflow works without it. In an additional real CPU inference smoke test, Qwen2.5-0.5B-Instruct Q4_K_M through llama.cpp b13733 returned a JSON mapping instead of the required citation array. The validator abstained with no citations. This checks safe rejection on one saved aggregate case, not model accuracy or reviewer productivity.

## Data and limitations

Source: [Hillstrom's original challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), [scikit-uplift documentation](https://www.uplift-modeling.com/en/stable/tutorials/hillstrom-email-data-analysis.html), [download mirror](https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz). The 64,000 customers were randomly assigned to one of three arms, approximately one third each. Seven pre-treatment covariates are used: recency, history (historical spend), men's and women's purchase flags, coarse geography, new customer flag and channel. Visit, conversion and post-campaign spend cannot enter policy features. The uncompressed file SHA-256 is recorded in the result. Individual customer-level records, selections and model artifacts are not committed.

This is a randomized historical policy evaluation, not a prospective implementation. Results rely on equal assignment probabilities, no interference between customers, and availability of pre-treatment fields. A random customer holdout is not a time, store or retailer holdout. The dataset is widely studied, so this is a frozen replay rather than novel causal discovery. Normal and bootstrap intervals condition on chosen policies and use customer-independent resampling, without accounting for all model-selection uncertainty. The contact budget is set as a fixed-capacity batch; the bootstrap does not refit or rerank it. A future actual experiment should compare the retained targeting rule with a no-email control, and test any new model only if revalidated.

The local model adapter bypasses proxies and rejects redirects. Its response must contain only distinct, supported citation IDs; unexpected fields or malformed responses cause abstention. An alternate `--report` is identified in the evidence references rather than labeled as the bundled report. The report must have a valid positive contact-budget fraction.
