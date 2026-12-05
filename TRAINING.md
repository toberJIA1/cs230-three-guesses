# What was trained

The base Transformer and LSTM came from the existing course milestone. The two matched continuation runs, the gate fits, and three-seed Transformer experiments at two budgets and with supplied keyboard locale were executed for the final project. All targets below are sampled character positions, including revisits to the same 9.92M-character corpus.

| Run | Starting weights | Updates | Sampled targets | Training device |
| --- | --- | ---: | ---: | --- |
| Milestone Transformer, 4.51M parameters | Random, seed 0 | 8,655 | 283,607,040 | M4 Pro, MPS |
| Milestone LSTM, 9.08M parameters | Random, seed 0 | 11,215 | 367,493,120 | M4 Pro, MPS |
| CE continuation | Milestone Transformer | 512 | 1,048,576 | M4 Pro, MPS |
| CE + rank continuation | Same milestone Transformer | 512 | 1,048,576 | M4 Pro, MPS |
| Short-budget Transformer, seed 17 | Independent random initialization | 3,072 | 25,165,824 | M4 Pro, MPS |
| Short-budget Transformer, seed 29 | Independent random initialization | 3,072 | 25,165,824 | M4 Pro, MPS |
| Short-budget Transformer, seed 43 | Independent random initialization | 3,072 | 25,165,824 | M4 Pro, MPS |
| Full-budget Transformer, seed 17 | Random initialization | 8,655 | 283,607,040 | Apple M4 Pro, MPS |
| Full-budget Transformer, seed 29 | Random initialization | 8,655 | 283,607,040 | NVIDIA GeForce RTX 3090, CUDA |
| Full-budget Transformer, seed 43 | Random initialization | 8,655 | 283,607,040 | NVIDIA GeForce RTX 3090, CUDA |
| Matched device comparison, seed 17 | Same primary seed on another backend | 8,655 | 283,607,040 | NVIDIA GeForce RTX 3090, CUDA |
| Locale-conditioned Transformer, seed 17 | Same CUDA backbone as untagged control | 8,655 | 283,607,040 | NVIDIA GeForce RTX 3090, CUDA |
| Locale-conditioned Transformer, seed 29 | Same CUDA backbone as untagged control | 8,655 | 283,607,040 | NVIDIA GeForce RTX 3090, CUDA |
| Locale-conditioned Transformer, seed 43 | Same CUDA backbone as untagged control | 8,655 | 283,607,040 | NVIDIA GeForce RTX 3090, CUDA |
| Extended ordinary Transformer, seed 17 | Full-budget seed-17 CUDA model and optimizer | 8,655 additional | 283,607,040 additional | NVIDIA GeForce RTX 3090, CUDA |
| Extended locale-conditioned Transformer, seed 17 | Full-budget seed-17 CUDA model and optimizer | 8,655 additional | 283,607,040 additional | NVIDIA GeForce RTX 3090, CUDA |

The original short- and full-budget regimens each used three independent initializations (17, 29 and 43). The double-budget follow-up continued seed 17 only. Short-budget training used 3,072 updates of 16 sequences and a 25.17M-target budget. Full-budget training used 8,655 updates of 64 sequences and a 283.61M-target budget per run, totaling 850,821,120 target presentations for the three primary full-budget runs. A separate CUDA repeat of seed 17 contributes another 283,607,040 presentations and is outside the three-seed summary. Both regimens use 512-character windows. Changing budgets also changes batch size and the length of the step-indexed decay. The historical model used time-indexed decay and is tabulated separately.

## Training evidence

- [Original Transformer log](baseline/results/transformer.json) and [original LSTM log](baseline/results/lstm.json) record architecture, device, updates, wall time, and logged losses.
- [Fine-tuning log](results/finetune_training.json) records the shared initial-state digest, common data digest, per-arm losses, output digests, GPU execution times, and the 512th optimizer update. Direct tensor comparison against the initial state found 4,508,413 changed parameter values in CE and 4,508,414 in CE + rank, counting tied embeddings only once.
- The [seed protocol](results/seed_study_protocol.json) fixes all three seeds and the training budget. The trained weights and initializations for each run have separate hashes. The [seed 17](results/seed_study_training_17.json), [seed 29](results/seed_study_training_29.json) and [seed 43](results/seed_study_training_43.json) traces store minibatch losses and cumulative training time.
- Full-budget training traces for [seed 17](results/fullbudget_training_17.json), [seed 29](results/fullbudget_training_29.json), [seed 43](results/fullbudget_training_43.json) contain sampled-target counts, elapsed time, device, and model hashes. The [fixed evaluation protocol](results/fullbudget_eval_protocol.json) and [full-budget results](results/fullbudget_eval_summary.json) identify the methods and paired text intervals for both benchmarks.
- The [seed-17 device comparison](results/fullbudget_bridge_summary.json) is a matched repeat outside the three independent runs. Its [registered protocol](results/fullbudget_bridge_protocol.json), [CUDA training trace](results/fullbudget_bridge_training_17_cuda.json), and [MPS](results/fullbudget_bridge_fingerprint_17_mps.json) and [CUDA](results/fullbudget_bridge_fingerprint_17_cuda.json) fingerprints record initialization, sampled window offsets and PyTorch versions. The [numerical initialization comparison](results/fullbudget_bridge_init_difference_17.json) gives the maximum absolute and RMS parameter differences.
- The [likelihood gate](results/hybrid_frozen.json) has four coefficients and an intercept fitted on development data. The [benefit router](results/benefit_router_frozen.json) is a 97-parameter neural network trained on 664,103 development positions for 20 epochs and 3,260 optimizer updates. Its output contains the learned tensors and per-epoch losses.
- The n-gram and word-prefix tables are fitted by counting the training text. The fixed interpolation weight and call thresholds are selected on a disjoint development subset. Timing passes, bootstrap resampling and held-out scoring do not update model parameters.

For the exact commands, input checksums, and layout of the companion weight archive, see [the reproduction instructions](README.md).

## Matched keyboard-locale training

The tagged runs add 850,821,120 sampled target presentations across three seeds. All use the same native CUDA controls as the locale evaluation. The backbone initialization hash must match within each pair. The language embedding contains an additional 2,560 parameters, bringing the total to 4,510,976. The [training protocol](results/locale_training_protocol.json) pins the corpus, locale-ID mapping and model code. The [seed 17](results/locale_training_17.json), [seed 29](results/locale_training_29.json) and [seed 43](results/locale_training_43.json) logs include the final weight hashes and per-step evidence. The [BOS frequency table](results/locale_bos_prior.json) records the top initial training characters for all ten locales.

The seed-17 budget extension used the same new training offsets for both models. Each final model saw 567,214,080 sampled targets over 17,310 updates. The [paired development-set results](results/budget_extension_summary.json) include the midpoint, terminal scores and text-sampling intervals. The original three-seed test results use the original budget.

## Longer matched web and assistant-command continuations

The study allocates five additional-update milestones (2,164, 8,655, 34,620, 69,240 and 129,825) to each of six continuations, starting from the original locale-conditioned CUDA models for seeds 17, 29 and 43. The data preparation produces 100,000,628 new web-token positions and 3,133,199 command-token positions, including separators. All six models use the same architecture and a batch of 32,768 targets per update. One quarter of the mixed arm's rows use commands. Complete milestones are recorded per seed, arm and step. The terminal comparison uses the largest common completed milestone. [Data manifest](results/scale_data_manifest.json) · [Primary protocol](results/scale_protocol.json) · [Template-similarity diagnostic](results/scale_novelty_protocol.json) · [Command-mode follow-up](results/scale_mode_protocol.json)

The M4 Pro post-training comparison updated the three mixed 34,620-step checkpoints under two objectives. Each arm used 512 updates of 32 command prefixes. The binary reward used sampled three-character lists. Per-seed training logs, held-out development counts, and the [paired summary](results/scale/bandit_summary.json) record this separate study.
