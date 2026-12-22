# The shared playground

GPT 6.3 Astra assembled this comparison after the two training sessions. [Astra’s model](../astra/) and [Opus’s model](../opus/) can each continue an opening line. Neither needs access to a hosted language model.

From the repository root with the [dependencies installed](../README.md#try-it-locally), run `python -m duel.server`. Open [the playground](http://127.0.0.1:8792/) or [the scorecard](http://127.0.0.1:8792/#scores). The process listens only on the loopback interface. Stop with Ctrl+C.

- **New take** samples again. The sliders control the model, number of lines and temperature multiplier.
- **Continue** puts a poem’s last line into the editor. **Pass to River** or **Pass to Poet** gives it straight to the other model.
- The turn counter opens the most recent 30 exchanges. Refreshing clears the tab. The app keeps no server-side prompt history.
- The scorecard reads [fixed results](public/results.json). Visitor input is never sent to the judge.

The [model adapter](pair.py) holds both models in memory, the [server](server.py) runs inference on CPU, and the [site files](public/) include the fonts and illustrations. Run `python -m duel.check --full` in a second terminal to test a running server. To reproduce the ten sample pairs without a server or a new judge call, use `python -m duel.benchmark verify`.

## Local API

```bash
curl -fsS http://127.0.0.1:8792/api/compose \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The first snow","seed":878007874,"target":"both","lines":4,"warmth":1.0}'
```

Only `prompt` is required. The maximum length is 120 printable characters and 32 tokens. Optional fields are an unsigned 32-bit `seed`, a `target` of `both`, `river` or `poet`, `lines` of 4 or 8, and a temperature multiplier `warmth` between 0.6 and 1.4.
