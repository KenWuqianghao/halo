# Voice intent and slot extraction with Ministral 3 8B

The `ft-mistral` submission uses Halo LoRA supervised fine-tuning on `mistralai/Ministral-3-8B-Instruct-2512-BF16`. It takes a transcribed voice request and returns the intent and the literal values of its slots as JSON. The training data use the en-US audio, lists, music, and play scenarios from Amazon MASSIVE v1.1. The preparation script preserves the official test cases and filters matching utterances from training and development.

Joint exact match rose from 644/2,016 to 1,404/2,016 on the official test subset over three matched seeds on one Modal H100. Slot micro F1 rose from 0.3602023608768971 to 0.6819006166122598. Mean generation time for a complete test pass rose from 49.80750522166661 to 56.39572131699996 seconds. The test covers four scenarios and does not measure out-of-domain rejection or recognize speech from audio.

The recipe, commands, and data preparation are in [Voice intent routing](massive_intent/README.md). The [run evidence](results/sz-massive-intent/RESULTS.md) records the evaluation conditions and diagnostics. The branch of the public fork is `submit/ft-mistral-intent-slots`. The public artifact links are pending.

Team lead: @KenWuqianghao

## Platforms used

Modal ran every GPU job on one H100 in the public Halo Hopper 1.3.0 image: the Halo SFT run, the development screens, the paired test, the ARC diagnostics and the clean-checkout replays. [Held-out test run](https://modal.com/apps/jiayou-zhong/main/ap-oWi1gorqQxFavaxNuuuzo3)

## What it builds on

- Amazon MASSIVE v1.1 (CC BY 4.0), the archive https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz with sha256 4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577: en-US train, dev and test utterances
- allenai/ai2_arc ARC-Challenge at revision 210d026faf9955653af8916fad021475a3f00453: general diagnostics

## Acknowledgment

- Rules read and accepted by @KenWuqianghao, 2026-12-02
- Rules read and accepted by @Sam120204, 2026-12-05
