# World Cup 2026 · Curaçao vs Côte d’Ivoire

**English** · [Español](README.es.md)

Côte d’Ivoire won 2–0 on June 25. The highest-ranked score in the saved output matched the final result, yet it carried just **12.73%** probability. All winning scores for Côte d’Ivoire together accounted for **79.20%**.

[Explore the analysis](world_cup_forecast.ipynb) · [FIFA matchday report](https://www.fifa.com/en/articles/matchday-15-round-up-review-highlights)

## What can be checked

V11 estimates scoring rates from match histories and builds an 81-score distribution using Poisson probabilities and a Dixon–Coles correction. Elo then adjusts the outcome probabilities. The original engine is in `prediccion_maxima_v11_backtesting_auto_colab.py`.

| Outcome | Colab report | Replay |
|---|---:|---:|
| Curaçao | 5.60% | 5.63% |
| Draw | 15.20% | 15.23% |
| Côte d’Ivoire | 79.20% | 79.13% |
| Exact score 0–2 | 12.73% | 12.70% |

The last row is part of the away win. The replay uses rounded scoring rates of 0.63 and 2.73, ρ = −0.079, an Elo gap of −454.8 and a final blend weight of 0.38. Report precision limits the comparison.

The selected profile got 72 of 120 outcomes right and ranked the actual score in its top five 66 times. The same matches informed selection across seven profiles. The report cannot establish when the forecast ran.

## Local setup

Extract all files into one directory and run these commands there.

```bash
python -m pip install -r requirements.txt notebook
python replay.py
python -m unittest -v
jupyter notebook world_cup_forecast.ipynb
```

## External data run

`python run_match.py` runs the Colab match configuration in a new folder with the four original manual results. It downloads [martj42 match history](https://github.com/martj42/international_results) and attempts to retrieve external Elo. Exact replication requires the original snapshots. Current ratings may include later matches. Both Elo weights are 1, adding the two gaps and amplifying their effect.

Tests cover probability normalization, the modal score and the date cutoff on synthetic matches. The full external run remains unverified.
