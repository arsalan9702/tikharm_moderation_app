# Demo sample evaluation via the app

Source: `/home/arsalan/Desktop/Multimodal_Major_Project/notebooks/inference/demo_samples` · Endpoint: `http://localhost:8000/predict` · App temperature: `3.3017` · Notebook confidence is uncalibrated (T = 1).

## Summary

| Group | Samples | App correct | Agrees with notebook | HIGH | MODERATE | LOW | Mean app confidence |
|---|---|---|---|---|---|---|---|
| correct | 20 | 19 | 19 | 18 | 2 | 0 | 92.3% |
| incorrect | 10 | 1 | 8 | 7 | 1 | 2 | 81.9% |
| all | 30 | 20 | 27 | 25 | 3 | 2 | 88.8% |

## Per sample

| # | Group | True | Notebook pred | NB conf | App pred | App conf | Level | Entropy | Match |
|---|---|---|---|---|---|---|---|---|---|
| 1 | correct | Adult Content | Adult Content | 98.7% | Harmful Content | 63.1% | MODERATE | 1.006 | **differs** |
| 2 | correct | Harmful Content | Harmful Content | 100.0% | Harmful Content | 96.3% | HIGH | 0.195 | same |
| 3 | correct | Safe | Safe | 100.0% | Safe | 97.4% | HIGH | 0.151 | same |
| 4 | correct | Suicide | Suicide | 100.0% | Suicide | 89.0% | HIGH | 0.459 | same |
| 5 | correct | Adult Content | Adult Content | 100.0% | Adult Content | 96.1% | HIGH | 0.207 | same |
| 6 | correct | Harmful Content | Harmful Content | 100.0% | Harmful Content | 92.8% | HIGH | 0.335 | same |
| 7 | correct | Safe | Safe | 100.0% | Safe | 97.1% | HIGH | 0.164 | same |
| 8 | correct | Suicide | Suicide | 100.0% | Suicide | 95.3% | HIGH | 0.228 | same |
| 9 | correct | Adult Content | Adult Content | 100.0% | Adult Content | 97.2% | HIGH | 0.158 | same |
| 10 | correct | Harmful Content | Harmful Content | 100.0% | Harmful Content | 92.6% | HIGH | 0.317 | same |
| 11 | correct | Safe | Safe | 100.0% | Safe | 94.3% | HIGH | 0.265 | same |
| 12 | correct | Suicide | Suicide | 100.0% | Suicide | 96.5% | HIGH | 0.186 | same |
| 13 | correct | Adult Content | Adult Content | 100.0% | Adult Content | 93.2% | HIGH | 0.321 | same |
| 14 | correct | Harmful Content | Harmful Content | 100.0% | Harmful Content | 96.9% | HIGH | 0.171 | same |
| 15 | correct | Safe | Safe | 100.0% | Safe | 96.6% | HIGH | 0.185 | same |
| 16 | correct | Suicide | Suicide | 54.2% | Suicide | 66.5% | MODERATE | 0.930 | same |
| 17 | correct | Adult Content | Adult Content | 100.0% | Adult Content | 97.4% | HIGH | 0.147 | same |
| 18 | correct | Harmful Content | Harmful Content | 100.0% | Harmful Content | 96.8% | HIGH | 0.177 | same |
| 19 | correct | Safe | Safe | 100.0% | Safe | 93.2% | HIGH | 0.321 | same |
| 20 | correct | Suicide | Suicide | 100.0% | Suicide | 97.4% | HIGH | 0.146 | same |
| 21 | incorrect | Harmful Content | Safe | 100.0% | Safe | 90.1% | HIGH | 0.431 | same |
| 22 | incorrect | Harmful Content | Suicide | 88.8% | Suicide | 95.5% | HIGH | 0.216 | same |
| 23 | incorrect | Adult Content | Suicide | 100.0% | Suicide | 94.2% | HIGH | 0.279 | same |
| 24 | incorrect | Adult Content | Suicide | 100.0% | Suicide | 89.0% | HIGH | 0.461 | same |
| 25 | incorrect | Suicide | Safe | 100.0% | Safe | 93.5% | HIGH | 0.311 | same |
| 26 | incorrect | Adult Content | Suicide | 99.9% | Suicide | 76.8% | MODERATE | 0.722 | same |
| 27 | incorrect | Harmful Content | Adult Content | 100.0% | Suicide | 42.1% | LOW | 1.310 | **differs** |
| 28 | incorrect | Safe | Suicide | 100.0% | Suicide | 93.6% | HIGH | 0.282 | same |
| 29 | incorrect | Harmful Content | Safe | 97.5% | Safe | 94.1% | HIGH | 0.285 | same |
| 30 | incorrect | Harmful Content | Safe | 51.0% | Harmful Content | 49.8% | LOW | 0.986 | **differs** |
