# Inkling 2 Mini log template recovery

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use track: Modal
- Team lead: @KenWuqianghao
- Branch of the public fork: pending the team's selection and publication

## What changed

Halo attention LoRA learned to recover a canonical log template from one rendered message.
The target replaces runtime values with `<*>` and preserves the literal message text.
The generator parses logging calls in pinned public Python repositories and samples synthetic
runtime values. Training and test projects are separate.

## Result

Exact templates rose from 237/576 to 456/576 over three paired evaluations on one H200.
Each greedy pass reused the same 192 cases. Character-span micro F1 rose from 0.5075921908893709 to
0.7902439024390244. The adapter scored 93/100 on the ARC-Challenge diagnostic, up from 92/100.
A regex baseline recovered 55/192 exact templates per pass. [Measurements](results/sz-inkling-log-templates/tables.md)

## Reproduce

Generate the frozen splits with the commands in the project README, train with
`competition/log_templates/train.yaml`, and score the base and adapter with the same evaluator.
The private Modal Volume holds the measured checkpoint. [Recipe and evaluation](log_templates/README.md)

## Sources and limits

The source manifest records the public Python repositories, licenses, and Git revisions.
The renderer approximates formatting widths and precision. The evaluation covers single
generated messages. Live logs and grouping remain unmeasured. The public adapter, generated
dataset, and writeup are pending. [Sources](log_templates/sources.tsv)

## Acknowledgment

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
- Rules read and accepted by: @Sam120204, 2026-12-05
