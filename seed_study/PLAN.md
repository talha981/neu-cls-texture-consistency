# Seed study: B against C with more seeds

Written on 17 December 2026, after the first experiment's test results had been seen and before any
model of this study was trained.

## Question
Does the consistency loss (C) give a higher noise macro-F1 than paired views alone (B)?

## Why a second attempt
The first experiment used 3 seeds. C minus B ranged from -0.126 to +0.091, too wide to judge.

## Fixed in advance
- Conditions: B and C only, C with λ = 0.5 (the value selected on validation data in the first experiment).
- Seeds: 45 to 64 (20 new seeds). The first three seeds are not mixed in.
- Unchanged: data split, filter, epochs, batch size, learning rate and test corruptions.
- Main measure: C minus B in noise macro-F1 (mean of Gaussian and shot noise, three severities), per seed.
- Rule: 95% t-interval of the 20 differences. Above zero: C is better. Below zero: C is worse.
  Containing zero: no evidence of a difference.
- All 20 seeds are reported, whatever the result. No seeds are added after looking at the result.

## Limits
- The test images are the same as in the first experiment, so this is a second experiment, not an independent test.
- 20 seeds can detect a difference of roughly 0.07. A smaller one may be missed.

## Run (GPU)
```
python seed_study.py --delete-weights --set data.root=PATH/TO/NEU-CLS
```
40 training runs, roughly 6 hours on a Kaggle T4. Run the same command again to resume.
