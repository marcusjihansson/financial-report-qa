# First-decision models · development only

**Decision:** keep all four fits as research artifacts. The boosted trees matched
stopping on all 79 development states by either stopping or choosing a tied
rerank. None of the models captured any of the eight opportunities to improve
on stopping. This comparison does not select a production model.

## Design

- Check the SHA-256 digests of the [Phase 8 labels](../phase8/README.md).
  Sort training IDs by SHA-256 and reserve every fifth row starting at index
  zero for calibration. Fit on 400 states (386 stop, 8 retrieve, 6 rerank);
  calibrate on 101 (97, 3, 1). The same 79 development states are used for
  each seed. Phase 8 already selected the search penalty on development.
- Features: raw and Platt facet scores, dense similarities, rank margins,
  pairwise redundancy, joint and complementary coverage, similarity entropy,
  round and remaining policy budget. Fit standardization on the 400 rows only.
  The two budget fields are constant at the first decision.
- For each action, use the difference between the largest regret on the row
  and that action's regret as its training weight. This equals utility above
  the worst action. Equal outcomes receive equal weight. The classical models
  fit weighted state/action pairs; PyTorch minimizes the equivalent weighted
  log loss. Scores target relative utility, not empirical class frequencies.
- Logistic regression uses L2 regularization (`C=0.1`); boosting uses 50
  depth-two stages with feature subsampling. The existing Transformer consumes
  three Platt pairs and adds a linear context head over standardized features.
  Train from scratch or initialize the encoder on synthetic source data and
  update rank-four QKV adapters plus the heads. Merge adapters for inference.
  Both neural fits use 60 full-batch AdamW steps.
- Temperature scaling minimizes tie-broken action log loss on calibration
  rows over 0.5–5.0. All runs selected the lower boundary. Development log loss
  improved, but temperature cannot change the argmax. These scores should not
  be interpreted as reliable probabilities of beneficial intervention.

## Reading the report

[Per-seed results](report.json) use seeds 42–46 and a single CPU thread.
Logistic regression is deterministic here. Five seeds measure initialization
or fitting variability, not five independent samples of questions. Each
`paired_ci` resamples the 79 question-level utility differences 10,000 times.
Positive `gain_vs_stop` is better; regret of zero means hindsight-optimal.
The report uses only complete triples, not all questions reaching the planner.

The local sweep took 13.9 seconds wall time including startup, calibration,
serialization and scoring. Fit times include synthetic initialization for
LoRA. Each saved artifact reproduced calibrated development logits exactly
after reload; action counts were also checked in a fresh Python process.
Local joblib files contain the model, scaler, action order and temperature.
Only the numeric report is distributed. No cloud run or test replay was used.
