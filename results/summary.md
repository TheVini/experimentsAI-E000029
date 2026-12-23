# E000029 results

| Width | Optimizer | fp loss | ternary loss | penalty (95% CI) | penalty / fp loss |
|---|---|---|---|---|---|
| 32 | adamw | 1.9711 | 2.2090 | +0.2379 [+0.2266, +0.2495] | +12.1% |
| 64 | adamw | 1.7786 | 1.9570 | +0.1784 [+0.1695, +0.1886] | +10.0% |
| 128 | adamw | 1.6266 | 1.7445 | +0.1179 [+0.1104, +0.1254] | +7.2% |
| 256 | adamw | 1.5750 | 1.6108 | +0.0358 [+0.0279, +0.0433] | +2.3% |
| 32 | muon | 1.8087 | 2.0809 | +0.2722 [+0.2633, +0.2811] | +15.0% |
| 64 | muon | 1.6471 | 1.8522 | +0.2051 [+0.1957, +0.2141] | +12.5% |
| 128 | muon | 1.5682 | 1.6705 | +0.1023 [+0.0929, +0.1121] | +6.5% |
| 256 | muon | 1.5738 | 1.5825 | +0.0087 [-0.0001, +0.0172] | +0.6% |

## Primary: S_muon − S_adamw (slope of the ternary penalty per doubling of width)

S_adamw = -0.0667, S_muon = -0.0893 nats/char per doubling; difference -0.0226 (95% bootstrap CI [-0.0284, -0.0168]); H1 (difference < 0, CI upper limit below 0): **supported**.

## Secondary (Holm over 2): does the penalty fall with width?

| Optimizer | slope per doubling (95% CI) | one-sided bootstrap p | p (Holm) | falls (CI < 0) |
|---|---|---|---|---|
| adamw | -0.0667 [-0.0711, -0.0624] | 0.0000 | 0.0000 | yes |
| muon | -0.0893 [-0.0933, -0.0854] | 0.0000 | 0.0000 | yes |

## Exploratory: penalty under Muon minus penalty under AdamW, per width

| Width | difference (95% bootstrap CI) |
|---|---|
| 32 | +0.0343 [+0.0196, +0.0485] |
| 64 | +0.0267 [+0.0129, +0.0397] |
| 128 | -0.0156 [-0.0273, -0.0035] |
| 256 | -0.0271 [-0.0386, -0.0155] |

## Seconds per run (mean)

| Width | fp_adamw | fp_muon | tern_adamw | tern_muon |
|---|---|---|---|---|
| 32 | 17 | 21 | 42 | 44 |
| 64 | 16 | 21 | 41 | 45 |
| 128 | 15 | 22 | 46 | 46 |
| 256 | 26 | 31 | 51 | 58 |

Diverged final runs: 0.
