# Phase 12c · Finance report explorer

The [web demo](../../README.md#finance-demo) connects the [Phase N search
service](../phaseN/README.md#n8--finance-service) to the [finance answer
program](README.md). Live mode loads the [selected planner](instructions.json)
and uses the original answer and verifier signatures. Only five retrieved
passages go to the extraction step. The service retains the source ID for
each citation, checks table cells or quotes, and evaluates arithmetic with
the restricted expression parser. The verifier judges evidence relevance.

## Hand-checked examples

All three questions refer to one reconciliation table. We reviewed its
header, units and rows before running the examples. The table gives figures
in thousands of dollars and includes 2014–2018. These are deliberately
chosen demonstration cases, with no claim about accuracy on new reports.

| Case | Expected behavior | Guided | Live |
|---|---|---|---|
| Calculate | Use the 2018 and 2017 revenue cells in row 4. Subtract 2,214,253 from 3,298,177 to get 1,083,924 in thousands. | Passed | Passed |
| Look up | Cite the 2018 bitcoin cost of 164,827 in thousands from row 7. | Passed | Passed |
| Missing year | Withhold an answer for 2035. | `missing_year` | `missing_support` |

Guided mode resolves a reviewed table ID and year columns from actual
retrieval results. It abstains if the table or year is absent. This mode
uses hand-authored rules and runs without a language model. Both the
accelerated and exact NumPy paths passed. The separate live check used
VNNI and OpenRouter, with eight metered calls totaling **$0.001075**.
Live output can vary between runs. The script checks the expected numbers,
source table and arithmetic result; a provider failure does not count as a
correct abstention.

## Reproduce

With the snapshot and example checkpoint in place, run from the project
root in the environment described in the [setup](../../REPRODUCING.md#finance-demo):

```sh
export FINANCE_SEARCH_DIR="$PWD/runs/native/serve" EMBEDDING_BACKEND=hash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/check_finance_demo.py
FINANCE_SEARCH_BACKEND=numpy .venv/bin/python scripts/check_finance_demo.py
```

Optional paid check, using the same ledger as the live application:

```sh
set -a && source .env && set +a
.venv/bin/python scripts/check_finance_demo.py --live
```

The earlier answer experiment measured the FP32 system. N7 evaluated
retrieval quality after compression. The three examples do not establish
end-to-end F1 for the accelerated service. In particular, a valid citation
can still refer to the wrong report, and correct arithmetic can use the
wrong operands. Review the source and units before relying on any result.
