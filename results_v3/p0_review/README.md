# P0 supplementary audit

Exploratory CPU analyses on the eight original seeds (800–807), paired within run. Original and new comparisons should be reported separately. The archive gives Auto 96.8125% and 123-example replay 87.5313%, with a paired difference of 9.28 percentage points (95% CI 3.95 to 14.62). The CPU rerun below uses a shared A checkpoint for replay and a shared frozen checkpoint for the three routing conditions. On seed 800 the unmodified CPU source independently matches both CPU reruns. Minor training differences can change individual seed results. No independent preregistration is claimed.

| Condition | End of C, before A returns | End of A return | End of A return, unseen rows only |
|---|---:|---:|---:|
| Auto | 96.78% | 96.81% | 96.76% |
| Novelty without loss criterion for allocating new slots | 96.78% | 96.81% | 96.76% |
| Constant context token | 41.59% | 33.25% | 33.24% |
| Token-selected linear heads | 97.32% | 97.33% | 97.29% |
| Reservoir, 123 examples | 83.83% | 86.34% | 86.27% |
| Reservoir, 864 examples | 96.76% | 97.38% | 97.28% |

Each result averages A, B and C equally per seed. Out of 9,600 test rows, 4,070 occur in that seed's training pool. The last column excludes these rows using the original context labels before any input intervention. Repetitions within the test set retain their original weight. This is a sensitivity analysis on the existing test set. There are only 7,168 possible sequences per context.

## Interpretation

All eight runs create two additional slots at steps 321 and 441 and route the entire return segment to slot 0. A accuracy is unchanged between the ends of A and C in all eight runs. In the causal model, position zero encodes only the regime marker. Removing the surprise condition for new slots reproduces all recorded routing events and scores. The loss criterion for initial freezing remains. A constant marker makes task identity ambiguous. This ablation cannot identify the effect of removing oracle boundaries alone.

With the same frozen representation, a separate linear classifier per observed marker is updated online from zero using a softmax residual, without a slow-head offset. This diagnostic uses the same examples, explicit context access and 6,144 bytes of head weights, excluding indexing metadata. It exceeds Auto by 0.52 pp (paired 95% CI 0.16 to 0.88 pp). Intervals and tests are exploratory, without multiplicity adjustment.

Three active slots hold 6,912 bytes of float32 keys and matrices, or 6,924 including counts. The original network allocates four slots (9,232 bytes including counts) even in inactive baselines. Seven int64 inputs plus a label cost 64 bytes per row, or 7,872 bytes for 123 rows, ignoring storage retained by tensor views and container overhead. Lossless uint8 encoding uses 8 bytes per row including the label, or 864 examples in 6,912 bytes. Both replay conditions use contiguous uint8 arrays and the original sampling schedule. This matches payload only. It does not measure peak memory, optimizer storage or runtime. The Auto minus compact replay difference is −0.56 pp (95% CI −4.27 to +3.15, paired t p=0.731, Wilcoxon p=0.688). No equivalence claim is made.

## Suggested Results paragraph

On a two-pair associative recall stream with observable context markers, the controller allocated three memory slots and reused the first upon return to the initial context in all eight seeds. Mean final accuracy was 96.81%, or 96.76% after excluding sequences found in the training pool. We observed no loss of initial-context accuracy before its return. Removing the surprise requirement for slot creation left routing and accuracy unchanged. A compact replay buffer with the same key-and-matrix payload achieved 97.38%. These findings support retention without raw-example storage when context cues are available.

## Reproduction

Use the original project environment. Run from the repository root. Use a clean output directory for a fresh training run as the training script resumes completed seeds. Each score in 800–807.json is [all test rows, train-disjoint test rows]. Step 320 is end A, 440 end B, 560 end C and 620 end A return. Seeds 800, 801 and 803–807 initially passed the step-260 freeze check, so their records omit the trigger field. Seed 802 crossed the EMA threshold at step 286. The final script handles both cases.

```sh
python3 -B -m metaphase_v3.check_p0_review
python3 -B -m metaphase_v3.exp_p0_review
python3 -B -m metaphase_v3.summarize_p0_review
```
