# Five-minute poster presentation

## 0:00–0:45 · Walk through one keystroke

Begin at the request for water. Before entering the next “t”, the 7-gram suggests “s”, “y” and “r”. The original cascade suggests “s”, “t” and “y”. Under the illustrated keyboard rule, a correct suggestion keeps the user in the three-choice interface. We score a potential visit to the full grid each time the target is absent. Actual typing speed would require observing people using the interface.

## 0:45–1:30 · Explain the language setting

At the beginning of a message there is no typed prefix. Without a language setting, the model must offer the same three starting characters across all ten languages. A multilingual keyboard can already know its selected language. We gave one shared Transformer a zero-initialized, learned 256-dimensional vector for each of ten locales. We reconstructed the source language for each CC-100 training line using the original shuffle and checked the per-language line and character counts. Each tagged model and its untagged counterpart shared the initial backbone, input windows, random seed and 8,655 optimizer updates on the same GPU. We evaluated three seed pairs. The primary comparison uses the frozen 75% neural and 25% count mixture in both arms.

## 1:30–2:40 · Compare three text-entry settings

Read the chart from top to bottom. All intervals use the signed chart axis, where positive means the tagged model makes fewer misses. On FLORES-200, giving the mixture the selected language yielded 2.37 fewer misses per 1,000 characters, with a paired 95% text interval of [2.04, 2.69]. That test contains 1,012 aligned IDs in 10 languages. On the independently held-out MASSIVE virtual-assistant utterances, the result was 10.48 fewer misses per 1,000 characters [9.45, 11.54] across 500 aligned IDs in 10 languages. The English typing study covered 500 phrases and gave 8.32 fewer misses per 1,000 characters [5.48, 10.98].

The MASSIVE comparison retains aligned IDs with no exact training-line match in any of the ten locales. All three effects compare the same pair of systems within each text. The chart averages effects over the three matched seeds. For multilingual test sets, each language has equal weight. Bootstrap intervals resample texts together across systems and fitted seed pairs. They reflect text sampling at those fitted weights. MASSIVE contains virtual-assistant utterance text. We evaluated those text sequences offline.

## 2:40–3:30 · Test a simpler first-character explanation

For the first position, count how often each character begins the training lines of the known language. Offer its three most frequent starts there and use the untagged system afterwards. On MASSIVE the first-character hit rates were 0.7% untagged, 10.6% with start counts and 9.7% with the tagged mixture. Across all MASSIVE positions, the tagged mixture produced 6.10 fewer misses per 1,000 characters relative to this count-corrected system, with interval [5.11, 7.10]. On MASSIVE characters after the first five targets, the tagged-versus-untagged effect was 2.79 fewer misses per 1,000 characters. Use these contrasts to explain where the observed change arises.

## 3:30–4:30 · Compare coverage and response time

Return to the original routing experiment on the right. The fixed mixture missed 32.61% of FLORES targets. The cascade missed 32.90% and used the neural model on 70.7% of positions averaged across languages. The separate full-budget study obtained mean cascade error 32.85% with a between-seed sample SD of 0.027 percentage points.

In batch-one cached replay on 4,279 dev keystrokes, the fixed mixture had median/p95 latency 0.51/0.97 ms. The cascade had 0.53/2.11 ms. When its next call catches up on intervening characters, it has to process 99.3% of the input positions. These times apply to the original untagged checkpoints on one M4 Pro CPU thread. Use your own judgment to explain how the worst waits and extra grid selections would matter in this interface.

## 4:30–5:00 · Give your deployment choice

On the nine non-English command locales, we also ran the same learned weights with the English tag. The correct setting yielded 113.74 fewer misses per 1,000 characters relative to forcing English. This tests a known wrong choice at inference time. Revisit the language selector. Describe an interface you would try with a user and how you would handle an incorrect language setting or a switch mid-message. State what you would measure beyond these offline shortlist and decoder timings.
