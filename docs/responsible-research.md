# Responsible research limitations

Binary compression can reduce storage, but it does not eliminate inference
compute, floating-point scales, excluded tensors, metadata, or runtime memory.
Do not describe a model as “1-bit” without publishing exact whole-artifact
accounting.

Small-model next-token metrics do not establish general capability, safety,
fairness, factuality, or downstream utility. Report confidence intervals and
failed runs; avoid selecting only favorable seeds. Compare dense, progressive,
and final sign views on frozen, contamination-reviewed evaluations.

Model outputs may reproduce training data or amplify harmful behavior. This
framework adds no safety alignment. Deployments need independent misuse,
privacy, security, and domain-specific evaluation.

Current limitations:

- no independently verified 90% capability-retention result;
- no production packed binary runtime in this release;
- no complete public end-to-end training runner;
- Pythia is a modified architecture/scale relative to the cited paper;
- SmolLM support is adapter-level and not a validated reproduction recipe.
