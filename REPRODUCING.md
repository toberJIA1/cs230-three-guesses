# Reproducing the experiments

This CS230 project predicts the next Unicode character from a text prefix. The interface offers three choices. FLORES-200 devtest covers 1,012 aligned sentence IDs in each of ten languages and 1,156,149 character positions. The study measures top-1 and top-3 errors, neural calls and batch-one latency. Follow-up experiments compare routing policies at matched development call budgets, evaluate a public English typing benchmark, and repeat training from scratch at two budgets, and test a user-selected keyboard language in three matched CUDA training pairs.

The [training provenance index](TRAINING.md) records initialization, training budget, checkpoints and verification evidence for each experiment.

## Inspect or reproduce the published numbers

Run the following commands from the repository root. The repository includes model definitions, training scripts, frozen configurations, per-language summaries and aligned per-sentence counts. The companion `checkpoints.zip` supplies 14 weights from the milestone, original continuations and matched training studies, plus four snapshots from the seed-17 budget extension. The checkpoint manifest identifies each file.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy matplotlib
python code/aggregate.py --project .
python code/latency_curve.py plot --results results --output report/latency-curve.pdf
```

This rebuilds `results/evidence.json` and `report/language-plot.pdf` directly from the archived counts. The second command plots the eight measured development threshold settings using the saved median and 95th-percentile latencies. Each positive comparison value means the model on the left had fewer top-three misses per 1,000 characters than its comparator. A top-three miss implies a trip to the full grid under the stated interface rule. The paired bootstrap samples the same 1,012 sentence IDs across languages and models, uses 2,000 draws and averages the ten language rates equally. Latency quantiles come from a separate 40-sentence dev replay.

## Set up the inputs for model execution

Use Python 3.11 or later and a C++17 compiler. The recorded neural runs used Python 3.12.7 and PyTorch 2.15.0 on an Apple M4 Pro. The analysis ran with NumPy 1.26.4 and Matplotlib 3.9.2. The confidence gate and sequential replay both support CPU execution. The lexicon kernel builds automatically on macOS or Linux.

```sh
python -m pip install torch certifi
unzip /path/to/checkpoints.zip -d .
```

If the original milestone data are available, copy the three processed files and the FLORES directory. Set `MILESTONE_DATA` to the original `code/data` directory on your system.

```sh
MILESTONE_DATA=/path/to/milestone/code/data
mkdir -p baseline/data
cp "$MILESTONE_DATA/train.txt" "$MILESTONE_DATA/vocab.json" "$MILESTONE_DATA/stats.json" baseline/data/
cp -R "$MILESTONE_DATA/flores" baseline/data/
```

Alternatively, regenerate the same files from the CC-100 streams and FLORES-200 archive. The preparation uses the first million characters per language, removes exact cleaned evaluation sentences from training, and fixes the pooled vocabulary at 99.9% coverage. The source hosts must be accessible for this option. FLORES-200 is distributed under CC BY-SA 4.0. [CC-100](https://data.statmt.org/cc-100/) · [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200)

```sh
python baseline/prepare_data.py --data_dir baseline/data --chars_per_lang 1000000 --coverage 0.999
```

Verify the supplied weights and the processed inputs before reproducing the reported run. These manifests use paths relative to this README. On Linux, `sha256sum -c` is equivalent.

```sh
shasum -a 256 -c baseline/checkpoints.sha256
shasum -a 256 -c baseline/data.sha256
```

## Run the frozen models

A source archive already contains the published result JSON files. The experiments below write new run outputs to `rerun/`, keeping the recorded results available for comparison. The hybrid command rebuilds the shared-vocabulary count model from the CC-100 text, loads the saved dev-only gate selection and scores the five frozen configurations on devtest. The LSTM and fine-tuning evaluator validates the two continuation checkpoint hashes against the training record.

```sh
mkdir -p rerun/results rerun/checkpoints
cp results/hybrid_frozen.json results/hybrid_dev_selection.json results/finetune_training.json rerun/results/
cp checkpoints/ce.pt checkpoints/ce_rank.pt rerun/checkpoints/
python code/hybrid.py --root baseline --out rerun/results --threads 4 --device cpu --resume-frozen
python code/finetune.py --milestone baseline --output rerun --phase dev --device mps
python code/finetune.py --milestone baseline --output rerun --phase devtest --device mps
python code/replay.py --root baseline --frozen rerun/results/hybrid_frozen.json --out rerun/results/replay.json
python code/latency_curve.py measure --root baseline --results rerun/results
python code/latency_curve.py plot --results rerun/results --output rerun/report/latency-curve.pdf
python code/everyday_final.py --root baseline --frozen rerun/results/hybrid_frozen.json --output rerun/results/everyday_final.json
python code/aggregate.py --project rerun
```

Use `--device cpu` for the two `finetune.py` commands on a CPU-only system, or `--device cuda` on an appropriate NVIDIA system. Floating-point ties can produce a few different candidate hits across backends. The rank ablation used MPS. The development-set gate fit, frozen hybrid evaluation and latency replay used CPU. Replay latency also depends on hardware and background load. The LSTM carries its state between characters, and the Transformer recomputes its prefix. Replay timing covers an in-memory prefix through generation of three Unicode outputs.

## Train the models again

To refit the logistic gate, omit `--resume-frozen`. The first three of every five aligned dev IDs fit the gate; the other two select the constant neural weight and cascade threshold. After writing the selected settings, the script scores the untouched devtest split for that run.

```sh
python code/hybrid.py --root baseline --out rerun/refit/results --threads 4 --device cpu
```

To repeat the controlled fine-tuning study, start both arms from the supplied original Transformer. This creates new checkpoints and a matching training record in `rerun/`. Then run the two `finetune.py` evaluation commands and the aggregation command above.

```sh
python code/finetune.py --milestone baseline --output rerun --phase train --device mps
```

Both arms use 512 updates × 16 sequences × 128 targets and the same sampled training windows and seed. The `ce_rank` arm adds 0.5 times a softplus top-three rival penalty. The historical LSTM and Transformer start from scratch with a 60-minute budget per model. To train new base models, use a separate baseline working directory. The exact number of optimizer steps depends on device throughput.

```sh
mkdir -p rerun/base
cd rerun/base
python ../../baseline/train_char_model.py --data_dir ../../baseline/data --arch transformer --minutes 60
python ../../baseline/train_char_model.py --data_dir ../../baseline/data --arch lstm --minutes 60
```

## Reproduce the workshop experiments

The original FLORES test results were already known when these follow-ups were designed. The gate, operating point and constant mixture weight were held fixed across both benchmarks and all three new random initializations. Sentence-bootstrap intervals describe corpus sampling. Cross-seed dispersion describes training variation.

The original trained model also runs on the public MacKenzie–Soukoreff English text-entry phrases. The evaluator verifies the original phrase-file SHA-256, retains published capitalization and checks for training overlap. The evaluated phrases and their collection procedure are available from the authors. [Phrase set](https://www.yorku.ca/mack/phrases2.txt) · [Collection and intended use](https://www.yorku.ca/mack/RN-PhraseSet.html)

```sh
mkdir -p external
curl -fL https://www.yorku.ca/mack/phrases2.txt -o external/phrases2.txt
python code/typing_transfer.py --root baseline --phrases external/phrases2.txt --frozen results/hybrid_frozen.json --output rerun/results/typing_transfer.json
python code/routing_controls.py --root baseline --results rerun/results
python code/benefit_router.py --root baseline --results rerun/results --cache rerun/router-cache --phrases external/phrases2.txt
python code/cached_replay.py --root baseline --results rerun/results
```

These routing and replay commands build on the frozen evaluation outputs generated above. The routing experiment compares the learned route with a matched-confidence rule and randomized-routing expectation. The secondary benefit router learns a small nonlinear model of the top-three gain from making a neural call, using the original gate-fit IDs and selection IDs. Cached replay times three randomized-order passes over the same dev prefixes. Skipped inputs are incorporated into the next neural call with causal attention, so a call can update more than one position. Add `--verify-only` for numerical prefix-equivalence checks without timing.

For the independent training replication, each seed (17, 29, 43) gets a fresh four-layer Transformer, 3,072 updates and 25,165,824 sampled character targets. Train in a fresh result directory, then evaluate the saved final update on each benchmark. To evaluate the provided models directly, copy `checkpoints/seed_study/` and the three `results/seed_study_training_*.json` files into the same relative locations under `rerun/` and start with the evaluate phase. Each evaluation verifies the expected checkpoint SHA-256.

```sh
python code/seed_study.py train --root baseline --out rerun --device mps
python code/seed_study.py evaluate --root baseline --out rerun --device cpu
python code/seed_study.py summarize --root baseline --out rerun
python code/seed_study_transfer.py --root baseline --out rerun --phrases external/phrases2.txt
python code/seed_study_calibration.py --root baseline --out rerun --phrases external/phrases2.txt
```

The last command evaluates a secondary calibration check devised after inspecting the first short-budget run. It selects a new fixed mixture weight separately for each trained seed using development IDs before evaluating it on both test sets.

## Full-budget replication

Each of seeds 17, 29 and 43 trains for 8,655 updates (64 sequences × 512 targets) with the same update-indexed learning-rate schedule. The original seed-0 checkpoint used a one-hour schedule. Score it separately as the historical reference. FLORES dev-selection IDs choose the fixed interpolation weight for each checkpoint before scoring either test set. The likelihood gate, one-feature threshold and learned gain policy stay fixed. All scoring runs use CPU float32. The paired bootstrap intervals resample text. Between-run SD describes the three new trained models.

The example below assumes the prepared data and companion weights are in place. It reads the archived model/results and writes new evaluation JSON under `rerun-full/`. The score subcommand checks the data and checkpoint hashes. The summary verifies every sentence-count file and checks that count-baseline predictions agree across seeds.

```sh
mkdir -p rerun-full/baseline rerun-full/results rerun-full/checkpoints/fullbudget
cp baseline/data.sha256 rerun-full/baseline/
cp results/hybrid_frozen.json results/hybrid_dev_selection.json results/hybrid_devtest_sentences.json rerun-full/results/
cp results/benefit_router_frozen.json results/benefit_router.json results/benefit_router_sentences.json rerun-full/results/
cp results/routing_control_rule.json results/typing_transfer.json results/fullbudget_eval_protocol.json rerun-full/results/
cp results/fullbudget_training_*.json rerun-full/results/
cp checkpoints/fullbudget/seed_*.pt rerun-full/checkpoints/fullbudget/
for seed in 0 17 29 43; do
  python code/fullbudget_eval.py score --root baseline --out rerun-full --seed "$seed" --phrases external/phrases2.txt
done
python code/fullbudget_eval.py summarize --out rerun-full
```

To train the full-budget models from random initialization, run `python code/fullbudget_train.py --root baseline --out rerun-training --device mps --seed 17` and repeat for seeds 29 and 43. On a CUDA machine, supply `--device cuda`. Python 3.10 users can invoke `code/fullbudget_train_py310.py` with the same arguments. That entry point supplies a chunked SHA-256 reader for Python versions that lack `hashlib.file_digest` and invokes the same training code. Interrupted runs resume from the latest restart state on the same device. Replace the archived weights and training records in the evaluation directory above with those from `rerun-training/` before scoring newly trained models.

For the separate matched seed-17 comparison, use `python code/fullbudget_bridge.py score --root baseline --out . --phrases external/phrases2.txt --threads 2` and `python code/fullbudget_bridge.py summarize --out .` in an independent extraction of the source and weights archives. The score subcommand reads the extra CUDA training log and `checkpoints/fullbudget_bridge/seed_17_cuda.pt`. The summary contrasts this run with the primary MPS17 checkpoint, using both `fullbudget_bridge_fingerprint_17_*.json` records. A positive difference means the CUDA-trained model incurred more misses per thousand. The paired intervals condition on one fixed seed. That CUDA repeat stays outside the three-seed mean.

Regenerate the method diagram and workshop figures using the reference results included in the source archive. The figures show independent domain transfer and compare training runs at both budgets.

```sh
python code/plot_routing_architecture.py --results results --output report/routing-architecture.pdf
python code/plot_transfer.py --results results --output report/transfer-plot.pdf
python code/seed_study_figure.py --results results --output report/seed-study.pdf
python code/plot_fullbudget.py --results results --output report/fullbudget-effects.pdf
```

## Known keyboard locale

This experiment uses the keyboard language setting as an input at every keystroke. Ten zero-initialized 256-dimensional vectors add 2,560 trainable parameters. Each tagged Transformer and its untagged control trained on the same RTX 3090, with identical starting backbone weights and the same training-window stream. Seed 17 uses the additional CUDA checkpoint for the matched comparison. Seeds 29 and 43 use their primary CUDA checkpoints. All six runs used 8,655 updates of 64 sequences of 512 targets. The primary fixed mixture gives the Transformer weight 0.75 in both conditions. The strong start prior replaces only the first shortlist with the most frequent initial characters of CC-100 lines in the known language.

The registered primary endpoint is average top-three error on FLORES across ten languages. Other outcomes use the 500 English typing phrases and a separately held-out set of assistant commands. The [input record](results/locale_eval_inputs.json) pins the external text manifest and the training-only start prior before tagged-model scoring. The [evaluation plan](results/locale_eval_protocol.json) fixes the paired methods, prefix strata, text weighting and uncertainty procedure. The [English casing audit](results/locale_case_audit.json) records first-character casing across all four sources. The [result summary](results/locale_eval_summary.json) reports the full-utterance effect and targets at positions 1, 2–5 and 6 onward. Intervals resample whole aligned text IDs across all languages and the three fixed training pairs. Between-pair SD is reported separately.

Download the official MASSIVE 1.0 archive and recover the 500 ranked test IDs using the supplied preparation script. Every locale uses the same IDs. The primary subset removes all translations of an ID when any translation exactly matches a normalized CC-100 training line. The [manifest](results/massive_manifest.json) records the pinned input and derived data hashes. The Amazon MASSIVE release is provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [paper](https://aclanthology.org/2023.acl-long.235/) and [official repository](https://github.com/alexa/massive).

```sh
mkdir -p external rerun/results
curl -fL https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz -o external/amazon-massive-dataset-1.0.tar.gz
python code/prepare_massive.py --archive external/amazon-massive-dataset-1.0.tar.gz --out external/massive-500 --manifest rerun/results/massive_manifest.json --root baseline
```

From a fresh extraction of the data, code and weights, rerun the registered scoring on CPU. These commands use the archived FLORES and York benchmark inputs prepared above, the three tagged models, and the three paired untagged CUDA controls. Numerical summaries can also be rebuilt from the per-ID files alone.

```sh
for seed in 17 29 43; do
  python code/locale_eval.py score --root baseline --out . --seed "$seed" --phrases external/phrases2.txt --massive-dir external/massive-500 --massive-manifest results/massive_manifest.json
done
python code/locale_eval.py summarize --out .
python code/locale_case_audit.py --root baseline --phrases external/phrases2.txt --massive-dir external/massive-500 --output rerun/results/locale_case_audit.json
python code/plot_locale.py --results results --output report/locale-effects.pdf
```

To retrain the tagged models in a new directory, run `python code/locale_train.py --root baseline --out rerun-locale --prepare`, then `python code/locale_train.py --root baseline --out rerun-locale --device cuda --seed 17` and repeat for 29 and 43. The [training protocol](results/locale_training_protocol.json) fixes the language-vector and corpus mapping, and the [zero-vector audit](results/locale_zero_tag_audit.json) checks that the original backbone outputs, gradients and initialization RNG agree before optimization.

## Files

| File | Contents |
| --- | --- |
| `baseline/` | Original corpus preparation, both original neural architectures/training, historical Python count baseline and bootstrap, original configurations and dev logs |
| `code/hybrid.py`, `code/lexicon.cpp` | Shared-vocabulary count model, fit/selection splits, frozen mixture and conditional routing |
| `code/finetune.py` | Matched fine-tuning, dev/devtest evaluation and aligned sentence counts |
| `code/replay.py`, `code/latency_curve.py` | Sequential CPU keystroke replay and the error/latency trade-off at eight gate thresholds |
| `everyday_probe.py`, `code/everyday_final.py` | Twelve authored English/Chinese message pairs and the five-model final evaluation |
| `code/aggregate.py`, `results/evidence.json` | Audited metrics, confidence intervals, per-language effects, frozen configuration and latency evidence |
| `results/*_sentences.json` | Counts per aligned sentence used to reproduce interval estimates |
| `results/everyday_final.json` | All 359 target positions and their model-specific candidate lists |
| `code/seed_study*.py` | Three independent training runs, sentence-paired evaluation, a dev-only weight-refit diagnostic, external typing evaluation and training curves |
| `code/routing_controls.py`, `code/benefit_router.py` | Matched-call confidence and random controls, learned benefit policy, frozen selection and uncertainty |
| `code/cached_replay.py`, `results/cached_replay.json` | Deferred key/value-cache implementation, numerical checks and three-pass timings |
| `code/typing_transfer.py`, `code/plot_transfer.py`, `results/typing_transfer.json` | Frozen model results on the independent English text-entry benchmark and phrase-position diagnostics |

The full-budget protocol and results are in `results/fullbudget*.json`. The [poster builder](poster/build_poster.py) reads the same published metrics and regenerates the print poster and [five-minute speaking guide](poster/speaking-guide.md) when ReportLab is installed.

## First-keystroke follow-up

The first-key rule uses the fitted locale frequency table on an empty prefix and the tagged mixture thereafter. Its [follow-up protocol](results/first_key_protocol.json) was fixed after the original 500 MASSIVE IDs were scored and before scoring the remaining IDs. [Held-out results](results/first_key_confirmation.json) include the surviving IDs, exclusions, candidate sets, seed-specific effects and a paired interval. The script cross-checks the empty-prefix candidates against the earlier full-sequence scores before reporting the whole-text difference. From the unpacked code and weights, with the prepared baseline and official MASSIVE archive in place, run

```bash
python code/first_key.py --root baseline --project . --archive external/amazon-massive-dataset-1.0.tar.gz
```

## Doubling the CUDA training budget

The follow-up fixes the two original seed-17 CUDA models and a common new sequence of training windows. Each model resumes its AdamW state for another 8,655 updates. The midpoint and terminal weights are in the companion weights archive. Accuracy is measured at all three budgets on the same 398 aligned FLORES development IDs in ten languages. The intervals resample texts for this one training pair. [Protocol](results/budget_extension_protocol.json) · [Top-one, top-three and paired contrasts](results/budget_extension_summary.json)

To score the supplied checkpoints on CPU, extract both archives and prepare the original data as above.

```sh
for step in 0 4328 8655 summarize; do
  python code/budget_extension_eval.py --root baseline --out . --step "$step"
done
```

To reproduce the additional optimization, supply the two original CUDA training directories containing both `seed_17.pt` and `seed_17.restart.pt`. The continuation verifies each parent's published digest and checks that the model in its optimizer checkpoint matches. Use the recorded training stack for exact parents. Write new checkpoints to a separate directory.

```sh
python code/budget_extension.py --root baseline --protocol results/budget_extension_protocol.json --untagged rerun-training/checkpoints/fullbudget --tagged rerun-locale/checkpoints/locale --out rerun-extension
```

## Training on more web text and assistant commands

The matched long runs start from the three original locale-conditioned CUDA models. Each seed has a web-only continuation and a continuation that replaces one quarter of its windows with command-training windows. Each receives identical language draws and the same optimizer schedule. The input preparation filters reserved evaluation text, deduplicates fresh web lines and keeps the vocabulary fixed. The original count model stays fixed for both neural arms. A separate language-specific command 7-gram uses the same retained command texts as the mixed arm. The protocol records the operational cutoff from the course run. [Training and evaluation protocol](results/scale_protocol.json) · [Processed data fingerprints and retained training IDs](results/scale_data_manifest.json)

The final matched checkpoint is 69,240 additional updates. Training stopped before the scheduled time limit after review of development coverage and before terminal test scoring. The queued original-corpus control did not run. [Early-stop record](results/scale/early_stop.json)

Generate the streams from the public sources with the original baseline data already present. The script verifies the MASSIVE archive and records per-language token hashes. The original run used Python 3.12 on Mac for input preparation and Python 3.10 with PyTorch 2.8 on the 3090 for training. For scoring, extract the separate terminal weights archive into the same directory as the original weights. Each checkpoint sits under `checkpoints/scale/<arm>_<seed>/`.

```sh
python code/scale_data.py --root baseline --archive external/amazon-massive-dataset-1.0.tar.gz --phrases external/phrases2.txt --out scale-data
```

Training takes optimizer-inclusive parent checkpoints from the original locale trainer. Its `--out` directory holds independent atomic resume files. For a fresh run after the course deadline, set `STEP` to a registered milestone and pass `--replay-through` to use the original protocol and schedule through that update.

```sh
python code/scale_train.py --root baseline --parents rerun-locale/checkpoints/locale --data scale-data --protocol results/scale_protocol.json --out rerun-scale --replay-through "$STEP"
```

The development and test evaluation scripts consume identical sentence prefixes and produce aligned per-ID counts. Set `STEP` to the completed common additional update count. Parent and command-count scores use step zero. Repeat the neural score command for web and mixed arms and seeds 17, 29 and 43, then run the summary. Rebuild the table and figure with the plotting command.

```sh
python code/scale_eval.py --root baseline --project . --archive external/amazon-massive-dataset-1.0.tar.gz --phrases external/phrases2.txt --stage test --arm mixed --seed 17 --step "$STEP"
python code/scale_summarize.py --project . --stage test --step "$STEP"
python code/scale_novelty.py --root baseline --project . --archive external/amazon-massive-dataset-1.0.tar.gz --step "$STEP"
python code/scale_tables.py --project .
```

The command-mode follow-up first scores the five candidate weights on MASSIVE development for the three mixed checkpoints, then freezes the shared development choice. Test scoring uses that recorded weight. Reuse the `--root`, `--project`, `--archive`, `--phrases`, `--seed`, `--stage` and `--step` arguments from the score example with `code/scale_mode.py score`. Run `code/scale_mode.py freeze --project . --step "$STEP"` after the three development scores and `code/scale_mode.py summarize --project . --step "$STEP"` after the three test scores. [Command-mode selection and controls](results/scale_mode_protocol.json)

Multilingual Imagine is a separate test-only transfer check for AAC-style person-to-person messages. Download Keith Vertanen's [CC BY 4.0 Imagine archive](https://zenodo.org/records/23565608), checksum and scoring rules in the [protocol](results/scale_imagine_protocol.json). Only counts and IDs are redistributed. Run `python code/scale_imagine.py --project . --root baseline --data scale-data --imagine external/imagine.zip --archive external/amazon-massive-dataset-1.0.tar.gz --step "$STEP"` after freezing the command-mode weight. The official messages are crowd-authored, automatically corrected in English, and machine-translated for the other seven overlapping locales.

The simulated-reward post-training comparison starts from the three mixed models at 34,620 additional updates. Both arms use the same contexts and optimizer budget. One adds a score-function policy gradient for sampling a list that contains the known next character. Reward derivation, split rules and the frozen endpoint are in the [post-training protocol](results/scale_bandit_protocol.json). Run `code/scale_bandit_train.py --device mps` and then `code/scale_bandit_eval.py`, each with `--project . --root baseline --archive external/amazon-massive-dataset-1.0.tar.gz`. The archived sentence counts permit the paired comparison without training. Extract `posttraining-checkpoints.zip` into this directory for the three 34,620-step starting models and all six post-training weights.
