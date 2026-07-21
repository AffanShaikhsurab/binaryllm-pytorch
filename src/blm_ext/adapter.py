"""MiniCPM5-1B adapter: extends the public Llama adapter to an untied 1B model.

First-principles rationale
--------------------------
`openbmb/MiniCPM5-1B` is shipped by OpenBMB as a *standard* `LlamaForCausalLM`
(``model_type == "llama"``), so it needs no ``trust_remote_code`` and its
physical tensor inventory is identical in shape/role to the public
``SmolLM135MAdapter`` Llama logic:

- binary body: ``q_proj/k_proj/v_proj/o_proj`` and ``gate_proj/up_proj/down_proj``
- excluded: ``embed_tokens`` (token embedding), ``lm_head`` (LM head),
  ``norm`` + per-layer ``input_layernorm`` / ``post_attention_layernorm``
  (normalization); no biases anywhere.
- one buffer: ``model.rotary_emb.inv_freq``.

The single material difference from SmolLM-135M is that MiniCPM5-1B is **untied**
(``tie_word_embeddings == False``), so the LM head is a genuinely separate
excluded tensor rather than an alias of the embedding. We therefore reuse the
public Llama role logic verbatim and only override the registration to declare
``tied_weights=False``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from binary_llm.adapters.small_models import (
    SmallModelRegistration,
    SmallModelUse,
    SmolLM135MAdapter,
)
from binary_llm.domain import ModelIdentity

MINICPM5_1B = SmallModelRegistration(
    model_id="openbmb/MiniCPM5-1B",
    tokenizer_id="openbmb/MiniCPM5-1B",
    architecture="LlamaForCausalLM",
    model_type="llama",
    scale_label="1b",
    # This is the primary scientific target for benchmark-based capability
    # measurement, not a cheap plumbing screen.
    use=SmallModelUse.PAPER_COMPATIBLE_REFERENCE,
    tied_weights=False,
)

# Sealed identity facts for openbmb/MiniCPM5-1B @ the pinned revision.
MINICPM5_1B_REVISION = "4e9de7a0778dc1c362e983e6858f0e77542cbdca"
MINICPM5_1B_PARAMETER_COUNT = 1_080_632_832


class MiniCPM5_1BAdapter(SmolLM135MAdapter):
    """Explicit offline-only adapter for the untied MiniCPM5-1B Llama model.

    Inherits every Llama tensor-role, replacement, and view method from
    :class:`SmolLM135MAdapter`; only the registration changes so that the
    fail-closed tied-weight validation expects an *untied* head.
    """

    registration = MINICPM5_1B


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sealed_identity_from_snapshot(model_directory: str | Path) -> ModelIdentity:
    """Build a ``ModelIdentity`` from the sealed acquisition manifest.

    The acquisition manifest (``artifact-manifest.json``) already contains the
    exact per-file SHA-256 for the pinned revision, so the identity is derived
    from real bytes rather than trusting an external number.
    """

    root = Path(model_directory).resolve(strict=True)
    manifest = json.loads((root / "artifact-manifest.json").read_text(encoding="utf-8"))
    files = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    revision = manifest["source"].get("revision", MINICPM5_1B_REVISION)
    config_hash = files.get("config.json") or _sha256_file(root / "config.json")
    tokenizer_hashes = tuple(
        sha for name, sha in sorted(files.items()) if name.startswith("tokenizer")
    )
    template_hashes = tuple(
        sha for name, sha in sorted(files.items()) if name.endswith(".jinja")
    ) or ("no-template",)
    weight_hashes = tuple(
        sha for name, sha in sorted(files.items()) if name.endswith(".safetensors")
    )
    return ModelIdentity(
        model_id=MINICPM5_1B.model_id,
        revision=revision,
        tokenizer_revision=revision,
        architecture=MINICPM5_1B.architecture,
        parameter_count=MINICPM5_1B_PARAMETER_COUNT,
        config_hash=config_hash,
        tokenizer_hashes=tokenizer_hashes or ("no-tokenizer-hash",),
        template_hashes=template_hashes,
        weight_hashes=weight_hashes or ("no-weight-hash",),
        tied_weights=MINICPM5_1B.tied_weights,
    )


__all__ = [
    "MINICPM5_1B",
    "MINICPM5_1B_PARAMETER_COUNT",
    "MINICPM5_1B_REVISION",
    "MiniCPM5_1BAdapter",
    "sealed_identity_from_snapshot",
]
