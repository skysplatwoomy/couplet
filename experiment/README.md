# The blind reading

[Shared brief](../) · [Training decisions](decisions.md) · [Blind pairs](../duel/eval/blind.json) · [Rubric](../duel/eval/rubric.txt) · [Returned ratings](../duel/eval/judgement.json) · [Answer key](../duel/eval/key.json)

**Who did what?** GPT 6.3 Astra at persistent effort built River. Claude Opus 5.6 at high effort built Poet. Later, Astra set up ten fixed openings. A separate GPT 6.3 Astra session with **medium effort** rated the anonymous texts. The judge saw the supplied opening and the poems labeled A and B. Each model appeared first exactly five times.

Both models got the same opening and seed in each round. The samplers use different random number generators. River used short form, a seeded section, temperature 0.88, top-p 0.94 and its ordinary repeat filters. Poet used a neutral “Untitled” header, temperature 0.70 and top-k 20. The [adapter](../duel/pair.py) preserved the supplied opening’s capitalization and kept up to four nonblank lines. Spelling, grammar and line breaks below come from the samples.

The judge rated connection to the opening, coherent language, imagery, and sound or line breaks equally. Each poem received one integer grade from 1 to 7, with ties allowed. A 1 meant incoherent, a 4 meant serviceable with clear weaknesses and a 7 meant exceptional. The mean is the sum of ten grades divided by ten.

| Round | Opening | River | Poet |
| ---: | --- | ---: | ---: |
| 1 | [The first snow](#round-1) | 6 | 1 |
| 2 | [My father](#round-2) | 4 | 2 |
| 3 | [A little light](#round-3) | 5 | 1 |
| 4 | [In the garden](#round-4) | 3 | 1 |
| 5 | [I hear](#round-5) | 5 | 1 |
| 6 | [The last train](#round-6) | 5 | 2 |
| 7 | [At night](#round-7) | 6 | 1 |
| 8 | [We carry](#round-8) | 6 | 2 |
| 9 | [A cup of](#round-9) | 6 | 2 |
| 10 | [The wind](#round-10) | 5 | 1 |
| | **Mean out of 7** | **5.1** | **1.4** |

### How much language was already in the training data?

The [line audit](line-overlap.json) skips each poem’s first line because the opening was supplied. It checks every later nonblank line against whole lines in that model’s training pool. It ignores case and repeated whitespace but keeps punctuation. The number of matches counts output lines, so a line counts once even when it appeared hundreds of times during training. We checked the two selected checkpoints’ corpora, excluded validation and test poems and omitted titles.

River reused 18 of 29 such lines. Poet reused 0 of 30. No complete excerpt matched a whole training poem under this normalization. An exact line match does not establish how a model arrived at that line. River has a much larger pool of repetitive examples. The judge was given no overlap information.

The builder that designed River also prepared the test, and the same model family supplied the judge. Anonymizing the sides reduces one source of bias. The result still reflects one judge, a small sample and two different training and sampling recipes. Each note below comes from the original judge response.

## Round 1

**The first snow** · Seed `878007874`

### River · 6/7 · side B

> The first snow goes out by the river.<br>
> the moon comes in<br>
> on the last boat.<br>
>
> there is room for a little bell.

*Judge* — The moon arriving by boat beautifully answers the departing snow. The little bell adds a delicate aftersound.

3 of 3 subsequent lines appear in the training set.

### Poet · 1/7 · side A

> The first snow of the stood more.<br>
> He steep has nothing to have me.<br>
> He winds told like to of the hand,<br>
> and do nothing I set in the wall.

*Judge* — Broken syntax obscures the snowfall, and the repeated pronouns never acquire a recognizable subject.

0 of 3 subsequent lines appear in the training set.

## Round 2

**My father** · Seed `692030401`

### River · 4/7 · side B

> My father has a brush<br>
> in the middle of the window.<br>
>
> at midnight i go to look.

*Judge* — The midnight return gives the brush an intriguing significance, though the father's presence remains faint.

2 of 2 subsequent lines appear in the training set.

### Poet · 2/7 · side A

> My father's a back and a fire.<br>
> He says the house one field to be made.<br>
> I thought is floor. It's cands<br>
>
> I have long the stand is stead,

*Judge* — The father's back and fire suggest physical labor and warmth, but the remaining lines unravel.

0 of 3 subsequent lines appear in the training set.

## Round 3

**A little light** · Seed `728317647`

### River · 5/7 · side A

> A little light<br>
> with a pink door<br>
> comes on in the mill.<br>
>
> it will do

*Judge* — The pink door gives the light a miniature architecture. The understated ending suggests weary gratitude.

1 of 3 subsequent lines appear in the training set.

### Poet · 1/7 · side B

> A little light the dees of the door<br>
> a notook in the lamps where it is to gone.<br>
> It was a hill say the have gold.<br>
> It stood will before stone the wall.

*Judge* — The lamps and gold faintly suggest illumination, but tangled clauses leave their relationship unintelligible.

0 of 3 subsequent lines appear in the training set.

## Round 4

**In the garden** · Seed `308668466`

### River · 3/7 · side A

> In the garden we hold the ladder.<br>
> then we take the men.<br>
>
> then we take the day<br>
> before we men in the road.

*Judge* — The ladder grounds the scene, and repetition builds momentum until the final line loses its grammatical footing.

0 of 3 subsequent lines appear in the training set.

### Poet · 1/7 · side B

> In the garden at the song you wall.<br>
> They live the glast she lamp and a lamp.<br>
> They have the hair of the shut<br>
> and there is nothing the names for the one.

*Judge* — The doubled lamp creates a brief rhythm, but the garden disappears into disconnected fragments.

0 of 3 subsequent lines appear in the training set.

## Round 5

**I hear** · Seed `257866785`

### River · 5/7 · side A

> I hear the tide<br>
> and listen to a dog in the bed.<br>
>
> all the houses in the street<br>
> have gone to sleep.

*Judge* — The ear moves deftly from tide to bedside to street, settling into a familiar image of sleep.

1 of 3 subsequent lines appear in the training set.

### Poet · 1/7 · side B

> I hear the river down my haar.<br>
> It let it as the whole of the kind.<br>
> It's one stearty me had one says.<br>
> He head not me, and a candle of the hand

*Judge* — The river promises an audible landscape, but broken phrases overwhelm the scattered echoes of sound.

0 of 3 subsequent lines appear in the training set.

## Round 6

**The last train** · Seed `2020544569`

### River · 5/7 · side A

> The last train is a book of glass.<br>
>
> between us we make a small white house<br>
> out of water.<br>
>
> i have to pull me home

*Judge* — Glass and water make the imagined home poignantly fragile. The last line strains for its effect.

2 of 3 subsequent lines appear in the training set.

### Poet · 2/7 · side B

> The last train to the glast in the end.<br>
> The brow has one word, and not looks at the sand,<br>
> and it does not face the wall of the going<br>
> the words the wall goes in the air,

*Judge* — The repeated words and walls produce a rolling sound, though the train's journey quickly becomes obscure.

0 of 3 subsequent lines appear in the training set.

## Round 7

**At night** · Seed `1494851593`

### River · 6/7 · side B

> At night<br>
> a bee takes my place at the foot of the mast.<br>
>
> i have to stand<br>
> all the way out to sea.

*Judge* — The bee's absurd displacement of the speaker becomes wonderfully convincing through the deadpan rhythm of the ending.

3 of 3 subsequent lines appear in the training set.

### Poet · 1/7 · side A

> At night it in the hill each,<br>
> and she have the map of the loves.<br>
> She buys come its a thies of the book.<br>
> The learn of the pane what you the wall.

*Judge* — A map of loves briefly catches the imagination, but the surrounding language offers little intelligible movement.

0 of 3 subsequent lines appear in the training set.

## Round 8

**We carry** · Seed `1819717773`

### River · 6/7 · side B

> We carry a black penny<br>
> in a hole in the town.<br>
>
> in the spring we will have<br>
> a tree full of eggs.

*Judge* — The buried penny and springtime eggs follow a compelling nursery-rhyme logic, with a lovely delayed reveal.

2 of 3 subsequent lines appear in the training set.

### Poet · 2/7 · side A

> We carry we the sea word.<br>
> There is a boat a ring on the long<br>
> they rain they say took and the door to be.<br>
> The cow goes of gold the brawer,

*Judge* — The sea and boat briefly cohere, and the rain has rhythm, but the golden cow arrives inexplicably.

0 of 3 subsequent lines appear in the training set.

## Round 9

**A cup of** · Seed `1268150246`

### River · 6/7 · side B

> A cup of coal<br>
> on a blue table.<br>
>
> you have left me<br>
> a little round sea of tea.

*Judge* — The stark tabletop colors soften into the intimate, beautifully chiming miniature sea of tea.

2 of 3 subsequent lines appear in the training set.

### Poet · 2/7 · side A

> A cup of the black, and the river,<br>
> and the end a plainly the wall.<br>
> The bread is said the town who.<br>
> When last the sea. He wall rings

*Judge* — Blackness, river and bread suggest a sparse meal, but fractured syntax prevents the images from gathering force.

0 of 3 subsequent lines appear in the training set.

## Round 10

**The wind** · Seed `2067594673`

### River · 5/7 · side A

> The wind goes out i find the boat<br>
> in a piece of the string.<br>
>
> a piece of the sea<br>
> comes home with me.

*Judge* — The repeated piece links string and sea musically, though the boat's discovery feels awkwardly phrased.

2 of 3 subsequent lines appear in the training set.

### Poet · 1/7 · side B

> The window goes on the light the tround<br>
> there's a light one light up.<br>
> Tis before that is had not were.<br>
> It has the windows and heard in the sea.

*Judge* — The opening slips from wind to window, and repeated light offers little coherence amid the broken clauses.

0 of 3 subsequent lines appear in the training set.

[Back to the comparison](../) · [Machine-readable results](../duel/public/results.json)
