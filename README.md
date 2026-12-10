# Three Guesses, Ten Languages

Can a keyboard offer just three next characters and still help someone write with eye gaze or a single switch? This Stanford CS230 project evaluates a character Transformer and a 7-gram predictor across ten languages. The replay gives the keyboard the correct prefix and counts one visit to the full character grid whenever the intended character is missing. We measure shortlist coverage and decoder latency. No participants used the keyboard in this study.

[![Three Guesses, Ten Languages: final project poster](cs230-poster.jpg)](poster/cs230-poster-24x18.pdf)

## What changes when the training text changes?

Each neural model starts from the same locale-conditioned checkpoint as its matched counterpart. In the mixed condition, assistant commands replace one quarter of the web windows. Both conditions use the same inference lexicon. Top-three coverage is averaged equally over languages and across three training seeds at 69,240 additional updates.

| Held-out texts | Web only | Web + commands |
| --- | ---: | ---: |
| MASSIVE assistant commands, ten languages | 65.15% | 77.62% |
| Imagine AAC-style messages, eight languages | 69.59% | 70.93% |
| FLORES general sentences, ten languages | 70.35% | 69.53% |
| York typing phrases, English | 76.75% | 76.87% |

On MASSIVE the gain corresponds to about 125 fewer simulated grid visits per 1,000 characters. A command-specific 7-gram scores 79.07% on its own. Pairing it with the adapted Transformer reaches 80.28% when the input mode and locale are supplied. The Imagine messages were crowd-authored for AAC research, and typing time was not measured.

[Matched test scores and paired intervals](results/scale/test_summary_69240.json) · [Imagine transfer](results/scale/imagine_summary_69240.json) · [Command-mode comparison](results/scale/mode_test_summary.json)

## Reproduce the main comparison

Run from the repository root on macOS or Linux with Python 3.11 or later. This calculation uses the included per-text predictions and does not require a GPU or a corpus download.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch
python code/scale_summarize.py --project . --stage test --step 69240
```

## Repository guide

| Path | Contents |
| --- | --- |
| [baseline/](baseline/) | Original character models, corpus preparation, data fingerprints and milestone scores |
| [code/](code/) | Training, cached inference, routing, domain adaptation and evaluation scripts |
| [results/](results/) | Experimental protocols, aligned evaluation records and summaries |
| [REPRODUCING.md](REPRODUCING.md) | Environment setup, dataset sources, training commands and scoring instructions |
| [TRAINING.md](TRAINING.md) | Training budgets, devices, seed matching and checkpoint provenance |

The repository includes code and experiment results. The large checkpoint archives referenced in the training guide are separate project artifacts. The guide also describes how to regenerate models from data.
