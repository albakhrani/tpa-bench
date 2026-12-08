# Phase 0, review R1.5: does checkpoint selection explain the negative result?

Date: 24/11/2026. Runs by the author on the laptop GPU (RTX 4080 Laptop, same device as the archived records), with the unchanged `evaluate.py` and the archived checkpoints in `ckpt\` (70 runs: 7 arms x 10 seeds, R1b, scoring suite 5000-5009, 1 warm-up + 3 scored episodes per world):
```
python evaluate.py --scale tableV --regime R1b --seeds 10 --stochastic --scored 3 --final_ckpt | Tee-Object -FilePath revision2\out\P0_rescore_final_stochastic.txt
python evaluate.py --scale tableV --regime R1b --seeds 10 --scored 3 --final_ckpt | Tee-Object -FilePath revision2\out\P0_rescore_final_greedy.txt
```
These are the commands of the archived records (PROVENANCE.md) plus `--final_ckpt`. Comparison script: `p0_rescore_compare.py` (sha256 c9992e7f...), output below. Record hashes (sha256): final stochastic 1963ce19..., final greedy ebf92400....
Check of the parsing: the archived registered contrast SLG minus none (stochastic, best) is reproduced as -0.0087 (p = 0.030).

## Reading
- Checkpoint selection did not create the negative result. The selected (_best) checkpoints are slightly BETTER than the final ones, not worse: on urgent completion by 0.0043 over the 70 runs in the stochastic mode (paired p = 0.0014) and by 0.0033 in the greedy mode (p = 0.051); on overall completion by about 0.01 in both modes (expected, since selection used overall completion on the training world).
- No final checkpoint of any arm reaches the blind heuristic on urgent completion (0 of 70 in both modes; largest 0.2358 against 0.2571).
- The arm comparison is unchanged: all arms stay within 0.213 to 0.219 (stochastic, final); the registered contrast SLG minus none is -0.0064 (p = 0.021) at the final checkpoints against -0.0087 (p = 0.030) at the selected ones.
- 13 of the 70 runs have the final checkpoint as their selected one.
- Limit: selection on urgent completion (the paper's endpoint) cannot be re-scored from the archive, because only the final and best checkpoints were saved; this needs new runs (planned with the new registration).

## stochastic evaluation (blind heuristic: cr 0.5358, urgent 0.2571)

| arm | urgent, best | urgent, final | final - best (paired p) | best final seed | overall, best | overall, final |
|---|---|---|---|---|---|---|
| none | 0.2248 | 0.2194 | -0.0054 (0.150) | 0.2355 | 0.5007 | 0.4859 |
| S | 0.2168 | 0.2159 | -0.0009 (0.776) | 0.2358 | 0.5017 | 0.4929 |
| SL | 0.2173 | 0.2130 | -0.0043 (0.322) | 0.2281 | 0.5021 | 0.4921 |
| SLG | 0.2161 | 0.2130 | -0.0031 (0.505) | 0.2250 | 0.5038 | 0.4946 |
| window | 0.2207 | 0.2138 | -0.0070 (0.069) | 0.2232 | 0.4995 | 0.4842 |
| lstm | 0.2208 | 0.2169 | -0.0039 (0.193) | 0.2291 | 0.5060 | 0.4939 |
| attn | 0.2202 | 0.2145 | -0.0057 (0.112) | 0.2267 | 0.4985 | 0.4910 |

All 70 runs: urgent best 0.2195, final 0.2152, final - best -0.0043 (paired t, p = 0.0014); runs whose best checkpoint is the final one: 13; final runs at or above the blind heuristic on urgent completion: 0 of 70 (largest 0.2358).

Registered H1 contrast SLG - none (urgent, paired by seed): best -0.0087 (p = 0.030), final -0.0064 (p = 0.021).

## greedy evaluation (blind heuristic: cr 0.5358, urgent 0.2571)

| arm | urgent, best | urgent, final | final - best (paired p) | best final seed | overall, best | overall, final |
|---|---|---|---|---|---|---|
| none | 0.2044 | 0.2014 | -0.0030 (0.400) | 0.2151 | 0.5174 | 0.4975 |
| S | 0.1985 | 0.1973 | -0.0012 (0.822) | 0.2288 | 0.5173 | 0.5066 |
| SL | 0.1974 | 0.1929 | -0.0046 (0.323) | 0.2200 | 0.5166 | 0.5050 |
| SLG | 0.1984 | 0.1958 | -0.0026 (0.624) | 0.2094 | 0.5212 | 0.5119 |
| window | 0.1976 | 0.1936 | -0.0040 (0.402) | 0.2078 | 0.5099 | 0.4940 |
| lstm | 0.1990 | 0.1987 | -0.0003 (0.943) | 0.2106 | 0.5215 | 0.5080 |
| attn | 0.2050 | 0.1977 | -0.0073 (0.166) | 0.2169 | 0.5184 | 0.5070 |

All 70 runs: urgent best 0.2001, final 0.1968, final - best -0.0033 (paired t, p = 0.0506); runs whose best checkpoint is the final one: 13; final runs at or above the blind heuristic on urgent completion: 0 of 70 (largest 0.2288).

Registered H1 contrast SLG - none (urgent, paired by seed): best -0.0060 (p = 0.184), final -0.0056 (p = 0.068).

