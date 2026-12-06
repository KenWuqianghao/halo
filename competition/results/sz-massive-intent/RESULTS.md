# MASSIVE comparison on H100

Halo trained rank-8 attention LoRA for two epochs on 2,267 MASSIVE v1.1 utterances. On the 128-item development screen, joint exact match was 35/128 for base, 82/128 at step 142, and 92/128 at step 284. Step 284 advanced to the official test. [Training run](https://modal.com/apps/jiayou-zhong/main/ap-Vf8BWkjm2CKYoTfnmqXzoR) · [Development runs](development/summary.json)

Both model arms received the same prompts and decoding settings at seeds 42, 43, and 44. Joint exact match requires the same intent and the same multiset of literal slot pairs. The parser accepts a single complete Markdown fence around the JSON object and leaves the object untouched. The [paired test summary](test-summary.json) records per-seed counts and the bootstrap over unique utterances. [Held-out test run](https://modal.com/apps/jiayou-zhong/main/ap-oWi1gorqQxFavaxNuuuzo3)

| Held-out measure | Base | LoRA |
| --- | ---: | ---: |
| Joint exact match, all trials | 644/2,016 | 1,404/2,016 |
| Audio joint exact match | 115/186 | 158/186 |
| Lists joint exact match | 122/426 | 342/426 |
| Music joint exact match | 79/243 | 193/243 |
| Playback joint exact match | 328/1,161 | 711/1,161 |
| Intent accuracy | 1,400/2,016 | 1,847/2,016 |
| Slot micro F1 | 0.360 | 0.682 |
| Raw JSON validity | 405/2,016 | 2,016/2,016 |
| Mean generation time per 672-item seed | 49.8 s | 56.4 s |
| Median generated tokens per case | 27 | 22 |

The joint exact-match difference was 37.7 percentage points. The 95% paired bootstrap interval was +33.9 to +41.6 percentage points. The adapter fixed 803 base errors and introduced 43 new misses across the repeated trials.

The ARC-Challenge generation diagnostic scored 108/300 for the base and 130/300 for the adapter, with scorable answers on 116 and 139 trials respectively. On a distinct 100-question sample, forced-choice likelihood ranked the correct option first for 91 base and 92 adapter cases. Both diagnostics used the frozen step 284 adapter. [Strict generation report](arc/arc-results.json) · [Forced-choice report](arc/arc-forced.json) · [Diagnostic source](arc/diagnostic-source.tar.gz)

Twenty-seven project tests passed in the public Halo Hopper image. The image convention suite had the same 24 failing and 19 erroring test IDs on the candidate and its unchanged integration base. A smoke run with eight development cases reproduced identical predictions for both arms on the original competition base and a fresh candidate clone. It used the same project evaluator mounted alongside each checkout. The full public-artifact replay is pending. [Fresh-checkout smoke run](https://modal.com/apps/jiayou-zhong/main/ap-alYEtsfXdpkL49HMkSOWCB)

I also regenerated the frozen test file from the public MASSIVE archive and replayed all 672 cases at three seeds from separate clean Halo checkouts with the same project evaluator. The official base checkout reproduced 644/2,016 joint matches for the base model and 1,406/2,016 for the adapter. The candidate checkout produced 638/2,016 and 1,403/2,016 respectively. Individual sampled predictions varied across runs. Both replays used the cached public base weights and the private staged adapter. [Replay counts by seed](checks/full-reproduction.json) · [Full replay on H100](https://modal.com/apps/jiayou-zhong/main/ap-Zypp8p63cF0l0ceoM15Rt4)
