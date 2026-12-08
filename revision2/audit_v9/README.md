# audit_v9: checks of the numbers in manuscript v9 (25/11/2026)

Training-free scripts. All paths are relative to this folder: the scenario code (`env.py`) is two levels up, the Phase 0 scripts and records are one level up (`..\out`, `..\out0b`). `06_table_check.py` reads the manuscript from the folder given in the environment variable `MANUSCRIPT_V9`.

| Script | Purpose | Output |
|---|---|---|
| 01_gate_numbers.py | recompute every gate number of Section VI-A to VI-C from the archived records | out/01_gate_numbers.txt |
| 02_campaign_numbers.py | recompute the campaign table and tests from the record files | out/02_campaign_numbers.txt |
| 03_contrast_families.py | half-widths, upper bounds and detectable differences per contrast family | out/03_contrast_families.txt |
| 04_env_checks.py | statements about the simulator (overlap rate, set differences, three-event timing) | out/04_env_checks.txt |
| 05_reward_decomposition.py K N_WORLDS | splits the isolated objective value into flight energy, urgent bonus and other terms; asserts full state equality at herald onset | out/05_decomp_k{1,2,3}.txt, out/05_decomp_k{1,2,3}_n100.json |
| 06_table_check.py | compares the supplement tables with the JSON records | out/06_table_check.txt |
| 07_global_tier_clock.py | capture rate of the global tier clock | out/07_global_tier_clock.txt |
| 08_common_random_numbers.py | checks that policies do not consume the environment's random numbers | out/08_common_random_numbers.txt |

Worlds: calibration block 11000 to 11099 only (blocks 12000+ and 13000+ untouched). The decomposition with K=2 and 4 worlds was re-run after the paths were made relative and reproduced the earlier record exactly.
