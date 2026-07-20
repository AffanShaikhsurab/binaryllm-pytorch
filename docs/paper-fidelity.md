# Paper fidelity and ambiguities

Reference: *BinaryLLM: Breaking the Size Barrier of Language Models with One-Bit
Quantization*, arXiv:2402.04907.

The `paper_reference` arm preserves these visible choices:

- progressive function `tanh(t*x) / tanh(t)`;
- analytical derivative in backward, not an STE for the progressive operator;
- 20 phases;
- documented exponential schedule `1.3 * exp(0.22*c) - 1.3`;
- binary attention/FFN body with floating scales;
- declared higher-precision exclusions.

Ambiguities are not silently hidden. In particular, phase indexing may be
interpreted as `0..19` or `1..20`; the supplied Pythia reference configuration
binds `0..19`. The analytical-scale gradient treatment is also not established
as a unique paper requirement: the supplied configuration explicitly binds the
framework-selected `detached` choice and records that status. Exact corpus
construction, optimizer details, architecture
mapping, zero treatment, excluded-tensor representation, and capability metric
mapping can differ from the source setup. These choices must be recorded as
framework-selected or tested in matched ablations.

Pythia-70M is a bounded, architecture-porting experiment, not the paper's
original scale or architecture. Therefore even the `paper_reference` config is
a paper-method reference arm, not proof of exact result reproduction.

The public paper-reference budget floors are conservative anti-shortcut
guardrails, not paper-sourced exact training minima. Any shortened phase count,
reduced corpus, alternate schedule, or local tuning belongs in
`modified_development` and cannot inherit paper claims.
