# G1_RECORD — oracle-gate measurement (archived 2026-08-19)

Closes audit finding C5. Gate as registered (PREREG_R1B.md): oracle - blind surge_cr >= +0.08 AND blind surge_cr <= 0.25.

| construction | blind cr | blind surge_cr | oracle cr | oracle surge_cr | premium | G1 |
|---|---|---|---|---|---|---|
| A_design_seeds0-9_50eps_heuristicpy | 0.5551 | 0.2038 | 0.5721 | 0.2947 | +0.0909 | PASS |
| B_record_worlds5000-5009_w1s3 | 0.5358 | 0.2571 | 0.5215 | 0.2988 | +0.0417 | FAIL |

Interpretation: the gate passes on the design suite and fails on the record suite; the paper reports both, treats the record-suite premium as the operative prize for capture claims, and describes the discrepancy openly.
