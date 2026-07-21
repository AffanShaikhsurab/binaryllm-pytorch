"""Rung 2/3: end-to-end binary MiniCPM5-1B train + capability evaluation.

Loads the sealed dense snapshot, verifies the sealed data manifest, rebuilds the
deterministic corpus, converts the model to the BinaryLLM representation, then
runs Stage 1 (scale learning) + Stage 2 (progressive binarization) while
measuring capability (perplexity + real MC benchmarks) at every stage, paired
against the sealed dense baseline.

Usage:
    python scripts/train_eval_run.py <run_name> [--phases N] [--s1 N] [--s2 N]
"""

from __future__ import annotations

import argparse
import os
import sys

from blm_ext import paths as blm_paths

os.environ.setdefault("HF_HOME", str(blm_paths.cache_dir()))
os.environ.setdefault("HF_DATASETS_CACHE", str(blm_paths.cache_dir()))

import torch  # noqa: E402

from binary_llm.adapters import LocalSmallModelRequest  # noqa: E402
from blm_ext import data, orchestrate, train  # noqa: E402
from blm_ext.adapter import (  # noqa: E402
    MINICPM5_1B_PARAMETER_COUNT,
    MiniCPM5_1BAdapter,
    sealed_identity_from_snapshot,
)

SNAPSHOT = str(blm_paths.model_snapshot("minicpm5-1b"))
EXPERIMENT = "minicpm5-1b"
OUT_ROOT = str(blm_paths.output_root())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("run_name")
    p.add_argument("--phases", type=int, default=4)
    p.add_argument("--s1", type=int, default=40, help="stage1 steps")
    p.add_argument("--s2", type=int, default=40, help="stage2 steps per phase")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--train-seq-len", type=int, default=512)
    p.add_argument("--train-max-chunks", type=int, default=64)
    p.add_argument("--stage1-lr", type=float, default=1e-3)
    p.add_argument("--stage2-weight-lr", type=float, default=1e-4)
    p.add_argument("--stage2-scale-lr", type=float, default=1e-3)
    p.add_argument("--stage1-gradient-estimator", default="identity_ste")
    p.add_argument("--schedule-kind", default="paper_exponential")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"run={args.run_name} device={device} dtype={dtype}")

    # 1) sealed identity + model load (fail-closed on drift)
    identity = sealed_identity_from_snapshot(SNAPSHOT)
    assert identity.parameter_count == MINICPM5_1B_PARAMETER_COUNT
    adapter = MiniCPM5_1BAdapter()
    loaded = adapter.load_local(LocalSmallModelRequest(SNAPSHOT, SNAPSHOT, identity))
    tokenizer = loaded.tokenizer
    model = loaded.model.to(device).to(dtype)

    # 2) verify sealed data manifest, rebuild deterministic corpus
    manifest_path = data.manifest_path_for(EXPERIMENT, OUT_ROOT)
    verified = data.verify_manifest(manifest_path)
    print("data manifest verified:", manifest_path, "sha", verified["manifest_sha256"][:12])
    splits = data.build_corpus_splits("wikitext-2-raw-v1")
    corpus = data.PackedCorpus(splits, tokenizer, data.PackingPolicy(sequence_length=1024))

    # 3) configs
    phase_conv = f"0..{args.phases - 1}"
    train_cfg = train.TrainConfig(
        stage1_gradient_estimator=args.stage1_gradient_estimator,
        phase_count=args.phases,
        phase_index_convention=phase_conv,
        schedule_kind=args.schedule_kind,
        stage1_steps=args.s1,
        stage2_steps_per_phase=args.s2,
        stage1_lr=args.stage1_lr,
        stage2_weight_lr=args.stage2_weight_lr,
        stage2_scale_lr=args.stage2_scale_lr,
        grad_accum=args.grad_accum,
        seq_len=args.train_seq_len,
        microbatch=1,
        gradient_checkpointing=True,
        seed=args.seed,
    )
    orch = orchestrate.OrchestrationConfig(
        experiment=EXPERIMENT,
        out_root=OUT_ROOT,
        train_seq_len=args.train_seq_len,
        train_max_chunks=args.train_max_chunks,
    )
    print("train_cfg_hash:", train_cfg.config_hash()[:12], "phase_ts:", train.phase_ts(train_cfg))

    ckpt_dir = os.path.join(OUT_ROOT, EXPERIMENT, "checkpoints", args.run_name)

    bundle = orchestrate.run_end_to_end(
        model,
        adapter,
        tokenizer,
        corpus,
        device,
        train_cfg,
        orch,
        checkpoint_dir=__import__("pathlib").Path(ckpt_dir),
    )
    path = orchestrate.persist_orchestration(bundle, name=args.run_name, cfg=orch)

    # ---- report ---------------------------------------------------------- #
    print("\n=== STAGE CAPABILITY ===")
    for st in bundle["stage_capability"]:
        ppl = st["perplexity"]
        print(
            f"[{st['stage']}] ppl_loss={ppl['loss']:.4f} ppl={ppl['perplexity']:.3f} "
            f"finite={ppl['finite']}"
        )
        for name, s in st["benchmarks"].items():
            print(
                f"    {name:14s} acc={s['acc']:.3f} acc_norm={s['acc_norm']:.3f} (primary={s['primary_metric']})"
            )

    print("\n=== BOUNDARY LOSSES (dev-probe) ===")
    for k, v in bundle["boundary_losses"].items():
        print(f"  {k:40s} {v:.4f}")

    print("\n=== RETENTION vs DENSE ===")
    for name, r in bundle["retention"]["benchmarks"].items():
        flag = "PASS" if r["passes_0p90"] else "----"
        print(
            f"  {name:14s} dense={r['dense']:.3f} binary={r['binary']:.3f} "
            f"retention={r['retention']:.3f} [{flag} >=0.90]"
        )
    pplr = bundle["retention"].get("perplexity", {})
    if pplr:
        print(
            f"  wikitext ppl: dense={pplr['dense_perplexity']:.3f} "
            f"binary={pplr['candidate_perplexity']:.3f} "
            f"rel_degradation={pplr['relative_perplexity_degradation']:.3f}x"
        )

    print(
        f"\nelapsed={bundle['elapsed_seconds']:.1f}s "
        f"train={bundle['training_elapsed_seconds']:.1f}s peak_gpu={bundle['peak_gpu_gb']:.2f}GB"
    )
    print("persisted:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
