# What would explain Poet’s score?

This [follow-up](README.md) by GPT 6.3 Astra is separate from the two original builds. The notes below document the order of the checks, including choices made after looking at results. They were recorded locally and released together with the results.

## Checks specified before the new generations

1. Test the files against the original workspace. Reproduce the ten blind pairs, side mapping and numeric ratings. Call Poet’s own generate method with the same prefix and random state. Evaluate validation loss independently and check the training split, attention mask and alphabet. Run the original Opus training command in isolation once. The historical Python shuffle was unseeded, so weights will vary.
2. Repeat each of 20 openings with eight newly drawn seeds. Include the ten original openings and ten more whose words are in both training sets. Test the selected and final Poet checkpoints, an independent training run, temperature, a descriptive title, no header, a trailing word boundary and the generator’s native title-only use. Test River with and without its short forms, and include the book-only weights. Keep the published samples separate.
3. Train a 2 × 2 comparison using the unchanged Poet network. Switch the source book between the 88 Opus training poems and the 112 Astra training poems. Either omit all variations or include the 18,928 published short variations, cycling through the same 13 groups used by River. Apply a common lowercase layout, title, 60-character alphabet, optimizer and sample budget. Fix the endpoint at step 1,000 on the original 2,000-step schedule. Pair initialization and sampling seeds across all four treatments. Use two independent initializations. No validation-based picking among these controls. This tests the package of extra text, repetition and structure, without separating them. The identical optimizer settings apply within the eight controls. The original trainer uses a different second AdamW decay coefficient.
4. Evaluate text using lexical coverage, exact line reuse and two frozen outside language models. Give neither reference model the identity of the generator. Check whether each distinguishes real held-out lines from word-order shuffles. Use equally weighted prompts and account for repeated draws. No proxy is a substitute for a human poetry grade. Report evidence contrary to the proposed explanation.

The original published poems and curves, the start of the trainer rerun and the vocabulary intersection were examined before specifying these controls. No cutoff or seed is tuned using scores from the reference models. No conversation or generated text goes to an external scorer.

## Exploratory follow-up

The final checkpoint and cooler sampling each improved the initial English-likelihood results separately. Test the final checkpoint at 0.5 and 0.6 together with a space immediately after the supplied prefix. Report both settings on all 160 draws. Also remove all truncation at temperature 1 for the selected checkpoint to complement River’s raw controls. These are exploratory checks on the same inputs. They cannot establish an optimal setting or change the historical grades.

## Confirmation set

After inspecting the exploratory results, freeze the step-2,000 + space + temperature 0.5 setting. Compare it to original Poet, original River and book-only River. Use the first 20 qualifying three-word openings in a new manually drafted candidate list. Require that every word is in both training sets and the exact normalized sequence is in neither, excluding titles. Exclude prior openings and their extensions. The 20 prompts and 160 new random seeds are fixed in the script. Estimate the fluency gaps and within-excerpt repeated three-word sequences. This stage uses fresh outputs. The same two fluency measures are retained.
