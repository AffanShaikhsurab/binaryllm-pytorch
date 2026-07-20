# Evidence contracts

Evidence is append-only, content-bound metadata stored outside Git.

Every experiment should record:

- schema and software version;
- experiment ID and scientific classification;
- exact config SHA-256;
- model ID, full revision, tokenizer revision, and snapshot inventory hash;
- corpus source/license, immutable revision, split construction, and hashes;
- Python, PyTorch, CUDA, accelerator, and instance identity;
- seeds, budget ceilings, stopping reason, and checkpoint lineage;
- dense, progressive, and sign metrics evaluated on the same held-out protocol;
- binary payload, scale, metadata, and exclusion byte accounting;
- all failures and missing evidence without converting them to pass.

Environment smoke evidence is valid only for the exact configuration hash and
does not imply model, data, optimization, or training calibration. A full run
must reject missing, failed, or mismatched smoke evidence. Evidence files may contain
dataset/model-derived information and therefore stay in an external output
directory; only schemas and synthetic fixtures belong in this repository.
