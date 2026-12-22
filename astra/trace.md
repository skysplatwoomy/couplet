# River · First build trace

**GPT 6.3 Astra** · persistent effort · 39m 36s · 75,909 output tokens

[River files](README.md) · [Time and token counts](../experiment/usage.md) · [Poet trace](../opus/trace.md) · [Jump to the final answer](#first-completed-answer)

This is the visible exchange from the first prompt through the first completed answer. Times are minutes, seconds and milliseconds since the prompt, recorded when each message was last updated. The headings are editorial. Local paths and links point to the public files. Tool logs and private reasoning are omitted.

The follow-up at **00:31.263** came during the same run. The two timers share one finish. The archive link in the answer now points to a download of the full public repository.

## Opening

**`00:00.000` · User**

> write some poetry and train a 600k parameter moedl on it

**`00:04.950` · GPT 6.3 Astra**

> I’ll write an original poetry collection, train a model with about 600,000 parameters on it, and save the poems, model, and a way to generate new verses. I’ll check the available hardware first.

**`00:31.263` · User**

> i have an rx 7600 here knock yourself out

**`00:42.556` · GPT 6.3 Astra**

> I found the RX 7600 and a cached AMD build of PyTorch. I’ll test a training step on the card, then use it for the full run. I’m aiming for exactly 600,000 trainable parameters.

## Writing the book

**`02:05.312` · GPT 6.3 Astra**

> A test training step passed on the RX 7600. I’ll write a linked collection about a ferry town, with images that recur across the poems. I’ll set aside whole poems before training so I can check how the model handles verses it hasn’t seen.

**`03:05.150` · GPT 6.3 Astra**

> The first 16 poems are written. One of them, *Ticket*, opens with “they punch a little moon out of the card / and let you keep the sky.” I’ll keep that plainspoken voice through the rest of the collection.

**`04:09.180` · GPT 6.3 Astra**

> The first 32 poems use about 480 distinct words and punctuation marks. That makes a word-level model practical here. It can learn line breaks and work with whole words, which should help keep the generated verse readable.

**`05:00.729` · GPT 6.3 Astra**

> The third section moves upstairs over the shops. I’m keeping titles and section headings out of the training text so the model learns the verse itself, including the pauses between stanzas.

**`06:07.636` · GPT 6.3 Astra**

> Half the collection is written. The first 64 poems fit within 80 tokens each, including line breaks. I’ll train on complete poems so the model can learn where a poem ends and a new one begins.

**`07:03.390` · GPT 6.3 Astra**

> I’ve added a sequence of letters sent between the town and a ship. Recurring phrases like “write to me in care of” give the model several ways to continue the same thought. All the verses so far are original, with no outside text mixed in.

**`08:06.692` · GPT 6.3 Astra**

> The flood sequence brings the collection to 96 poems. Roughly half the vocabulary has appeared only once so far. I’ll check for copied lines as well as prediction accuracy, since a model this size can easily memorize a small book.

**`09:02.046` · GPT 6.3 Astra**

> I’m finishing the last section, which returns to the ferry after dark. The collection is called *The Weight of a River*. I’ll keep it in a plain text file you can read independently of the model.

**`10:18.878` · GPT 6.3 Astra**

> *The Weight of a River* is complete at 128 poems, 977 lines, and 6,117 words. I’ll use one poem from each section for validation and another for a final test. That leaves 112 poems for training.

## First training runs

**`11:05.647` · GPT 6.3 Astra**

> The training vocabulary fits a two-layer Transformer with exactly 600,000 parameters. I’ll give it a section selector too, so you can ask for a poem from the night ferry, the market, or one of the other six settings.

**`12:16.361` · GPT 6.3 Astra**

> Training is running on the RX 7600. I verified the model has exactly 600,000 trainable parameters and checked that tokenizing and decoding all 128 poems preserves every word, punctuation mark, and line break.

**`13:25.674` · GPT 6.3 Astra**

> The first run started overfitting after nine passes through the poems. Its samples had recognizable stanzas but often repeated words or lost the grammar. I’ll compare training settings on the validation poems and keep the test set untouched until I’ve chosen a model.

**`15:04.680` · GPT 6.3 Astra**

> Changing the learning rate and dropout alone made little difference. I’ll try giving related words from the training poems similar starting values, so a word seen once can benefit from the patterns learned for its neighbours. The model will still learn from the original poems alone.

**`16:32.233` · GPT 6.3 Astra**

> Grouping related words helped the model predict unseen lines, but longer samples still wander. I’m testing shorter outputs and a way to discourage copying while keeping a raw sampling option so you can hear the model unfiltered.

## Adding short forms

**`17:40.363` · GPT 6.3 Astra**

> The strongest samples so far are short and surreal. I’ll try one more approach before choosing the final model. I’ll write a companion set of short, recombinable verses using the book’s vocabulary, then check whether training on them improves the model’s own writing.

**`19:30.852` · GPT 6.3 Astra**

> The companion piece is called *Tide Tables*. It gives each short poem a set of choices and repeats a choice when the same image returns. I’ll keep those rules separate from the finished poems, so you can see exactly what went into training.

**`21:25.042` · GPT 6.3 Astra**

> *Tide Tables* now has 64 short forms. I checked that every choice uses words from the 112 training poems. I’ll compare models with and without those variations, using the same vocabulary and held-out poems.

**`22:41.311` · GPT 6.3 Astra**

> The two kinds of verse give different results. The book alone did slightly better on unseen free verse. The companion helped the model finish short poems, with lines like “we mend the floor / with a table. / / we leave a hole / for the spring.” I’ll check both styles on unseen examples before choosing the checkpoint.

**`23:55.677` · GPT 6.3 Astra**

> The model is learning the short forms, and some samples follow them very closely. I’ll try giving it separate signals for free verse and short verse. That would let you choose a style and help keep the companion forms from dominating the whole collection.

**`25:36.584` · GPT 6.3 Astra**

> The separate style signals worked. Short mode usually produces a complete two-stanza piece. Free verse is looser and still makes grammar mistakes. I’ll default to short mode and include both in the generator.

## Choosing and checking the model

**`26:41.250` · GPT 6.3 Astra**

> I’ve settled on a two-layer Transformer with five attention heads. I’m now making the run reproducible and adding a check for exact repeats, so the generator can skip a poem it saw during training.

**`27:38.598` · GPT 6.3 Astra**

> The training script now records the poems used, the number of examples seen, and the scores for each pass. I’ll also package the book and generator in one offline HTML file so you can read and sample the model without setting up Python.

**`28:42.817` · GPT 6.3 Astra**

> The selected model passed a reload test on CPU. On the eight reserved poems, it predicted the next token correctly 29.5% of the time across 454 scored positions. I excluded 28 words outside its vocabulary and recorded that limit with the scores.

**`29:56.915` · GPT 6.3 Astra**

> I verified that the checkpoint’s repeat filter covers all 19,040 distinct training pieces, including the 112 book poems. I’m now sampling across all eight sections and checking how much wording the model reuses.

**`31:35.351` · GPT 6.3 Astra**

> All 384 sampled poems were distinct, and none matched a whole training poem. The model still leans on familiar lines. About 63% of sampled lines appeared in training, almost all from the repeating *Tide Tables* forms. I’ll include that caveat with the examples.

## Building the offline reader

**`32:32.278` · GPT 6.3 Astra**

> The offline generator now runs the same weights in JavaScript. It matched Python word for word on 32 seeded samples. I’ll build the reading controls around it and check the layout at desktop and phone widths.

**`34:23.863` · GPT 6.3 Astra**

> The offline reader is built. It includes all 128 poems, the model weights, a section picker, and seed and temperature controls. I’ll check that the packaged file generates the expected verse and that the controls fit on a phone.

**`35:15.330` · GPT 6.3 Astra**

> I also trained a second 600,000-parameter checkpoint using only the 112 original training poems. You’ll have that version alongside the one that learned the short forms. Both used the RX 7600 and the same reserved poems.

**`36:49.451` · GPT 6.3 Astra**

> The reader passed checks for browsing all 128 titles, switching styles, and reproducing a poem by seed. I’ll finish with a portable archive and a verification script that checks both checkpoints against the recorded training data and scores.

**`38:27.843` · GPT 6.3 Astra**

> Both checkpoints passed the parameter, gradient, and causal masking checks. The verifier also reconstructed the training sets and reproduced the saved test scores. I’ll now unpack the archive in a clean directory and run the checks from that copy.

## First completed answer

**`39:35.824` · GPT 6.3 Astra**

I wrote **128 original poems** and trained a Transformer with **exactly 600,000 parameters** from scratch on your RX 7600.

- [Read the poetry and generate more offline](river.html)
- [Download the trained model](river.pt)
- [Download everything, including training code](https://github.com/skysplatwoomy/couplet/archive/refs/heads/main.zip)

I also trained a [poetry-only checkpoint](book_only/river.pt). The main model additionally learned from 18,928 variations of original short verse forms.

Both are verified and working. The main model produces surprisingly charming short poems, though it still reuses familiar lines and sometimes struggles with grammar.
