# Contributing

Contributions are welcome through
[GitHub issues](https://github.com/AffanShaikhsurab/binaryllm-pytorch/issues)
and pull requests.

1. Use Python 3.12.
2. Install `python -m pip install -e ".[huggingface,dev]"`.
3. Run `ruff check .`, `ruff format --check .`, and `pytest`.
4. Add tests for numerical or contract changes.
5. Label every experiment `paper_reference` or `modified_development`; document
   each deviation and never promote development evidence as a reproduction.
6. Do not commit models, corpora, outputs, evidence payloads, credentials, or
   personally identifying data.

Scientific changes should state the hypothesis, exact pinned inputs, budget,
stopping rules, and evidence contract. New model adapters must explicitly
inventory binary-body tensors and excluded tensors.
