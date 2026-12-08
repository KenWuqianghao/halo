# Voice intent and slot extraction with Ministral 3 8B

The `ft-mistral` submission uses Halo LoRA supervised fine-tuning on `mistralai/Ministral-3-8B-Instruct-2512-BF16`. It takes a transcribed voice request and returns the intent and the literal values of its slots as JSON. The training data use the en-US audio, lists, music, and play scenarios from Amazon MASSIVE v1.1. The preparation script preserves the official test cases and filters matching utterances from training and development.

Joint exact match rose from 644/2,016 to 1,404/2,016 on the official test subset over three matched seeds on one Modal H100. Slot micro F1 rose from 0.3602023608768971 to 0.6819006166122598. Mean generation time for a complete test pass rose from 49.80750522166661 to 56.39572131699996 seconds. The test covers four scenarios and does not measure out-of-domain rejection or recognize speech from audio.

The recipe, commands, and data preparation are in [Voice intent routing](massive_intent/README.md). The [run evidence](results/sz-massive-intent/RESULTS.md) records the evaluation conditions and diagnostics. The branch of the public fork is `submit/ft-mistral-intent-slots`. The public artifact links are pending.

Team lead: @KenWuqianghao

## Acknowledgment

- Rules read and accepted by @KenWuqianghao, 2026-12-02
- Rules read and accepted by @Sam120204, 2026-12-05
