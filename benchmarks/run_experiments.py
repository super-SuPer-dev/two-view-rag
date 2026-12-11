"""Run the Two-View RAG experiments: one entry point for every step of Group 0 - Group 7.

Run from the repository root (standard library only, any Python 3.10+ works):

    python benchmarks/run_experiments.py list                     every step, in run order
    python benchmarks/run_experiments.py data                     download + convert datasets (Group 0)
    python benchmarks/run_experiments.py group 3                  one experiment group
    python benchmarks/run_experiments.py all                      everything, in run order
    python benchmarks/run_experiments.py all --from 37            resume from step 37 (number from `list`)
    python benchmarks/run_experiments.py all --from std_pipeline_prep   ... or from a script's first step
    python benchmarks/run_experiments.py script head_local        one script (extra args are passed on)

Options: --dry-run (print commands only), --skip-llm (skip steps that need LM Studio; their answers are
copied from docs/results/, so the scoring steps after them still run).

Each step runs `python -m benchmarks.<group>.<script> <args>` in one of two environments:
    hf    transformers >= 4.48: BM25, cross-encoder rerankers, LLM scoring, SitEmb
    jina  transformers == 4.43.4: jina-v2 / jina-v3 / nomic embeddings (trust_remote_code)
By default through uv (`uv run --project benchmarks/envs/<env>`). With pip-made virtualenvs, pass
their interpreters instead: --python-hf PATH --python-jina PATH (or TVR_PYTHON_HF / TVR_PYTHON_JINA).

Order matters: later steps reuse embedding caches and result files written by earlier ones
(results/emb_cache/), so `all` does not run group by group. It follows the STEPS list below, which
moves between groups where a step needs another group's output (`list` shows each step's number).
A single `group N` runs that group's steps in the same relative order and assumes the steps it
depends on in other groups have already run.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
ARCHIVE_DIR = REPO_DIR / "docs" / "results"  # results of the original runs
RESULTS_DIR = Path(os.environ.get("TVR_BENCH_RESULTS", BENCH_DIR / "results")).resolve()  # as common/paths.py
LLM_NOTE = "needs LM Studio at localhost:1234 serving qwen3.8-27b"


@dataclass(frozen=True)
class Step:
    group: str          # package folder under benchmarks/
    script: str         # module name inside the group
    args: tuple = ()
    env: str = "jina"   # "jina" or "hf"
    llm: bool = False   # needs the local LLM server
    writes: tuple = ()  # result files of an LLM step; --skip-llm copies them from docs/results/ instead

    @property
    def command_text(self) -> str:
        return " ".join([self.script, *self.args])


G0, G1, G2, G3 = "g0_data", "g1_late_chunking", "g2_hl_pool_tvr", "g3_std_pipeline"
G4, G5, G6, G7 = "g4_chunking", "g5_e2e_llm", "g6_cost_latency", "g7_sota_gate"

GROUP_TITLES = {
    G0: "Group 0  Data: download + convert every dataset (and the BM25 / dense / hybrid baselines)",
    G1: "Group 1  Diagnosis of Late Chunking",
    G2: "Group 2  HL-Pool bounded context + TVR (z-max) retrieval",
    G3: "Group 3  Standard hybrid + cross-encoder pipeline, TVR-Rerank (22 datasets)",
    G4: "Group 4  Chunking robustness (17 strategies) + boundary ceiling",
    G5: "Group 5  End-to-end LLM answer quality",
    G6: "Group 6  System cost + real-world latency",
    G7: "Group 7  2025-2026 SOTA comparisons + pilot TVR-Gate",
}

# The list order IS the run order of `all`. It moves between groups because later steps reuse the
# embedding caches and result files of earlier ones: e.g. g3 std_pipeline_prep reads the answers that
# g5 e2e_rag writes, and g4 chunk_robust reads the output of g2 fusion / fusion2.
STEPS: list[Step] = [
    # Group 0: data. run_bench.py downloads Qasper / NitiBench / WangchanX and reports the baselines.
    Step(G0, "download_sources", env="hf"),
    Step(G0, "run_bench", ("all",), env="hf"),
    Step(G0, "prep_chunk_data", env="hf"),
    Step(G0, "build_data", env="hf"),
    Step(G0, "data_manifest", ("check",), env="hf"),
    # Group 1
    Step(G1, "chunking_bench", ("all",)),
    Step(G1, "diag_late_niti"),
    Step(G1, "diag_late_qasper"),
    Step(G1, "diag_late_niti_models"),
    Step(G1, "size_sweep"),
    Step(G1, "margin_test"),
    Step(G1, "bounded_late"),
    Step(G1, "path_b"),
    Step(G1, "conteb_eval"),
    # Group 2
    Step(G2, "head_local"),
    Step(G2, "fusion"),
    Step(G2, "fusion2"),
    Step(G2, "fusion3"),
    Step(G2, "fusion_topn"),
    Step(G2, "heldout"),
    Step(G2, "heldout2"),
    # Group 5
    Step(G5, "e2e_rag", llm=True, writes=("e2e_answers.json",)),
    Step(G5, "e2e_score", env="hf"),
    # Group 2
    Step(G2, "prefix_baseline"),
    # Group 7
    Step(G7, "insent_eval", ("prefix=1", "extend=0"), env="hf"),
    # extend=1 skips niti: one 19,722-token document makes ModernBERT's sliding-window mask need ~77 GB (transformers 5); the 5 ConTEB sets fit in 8,192 tokens, so they equal extend=0
    Step(G7, "insent_eval", ("prefix=1", "extend=1", "sets=football,geography,insurance,covid-qa,narrative-qa"), env="hf"),
    # Group 2
    Step(G2, "neighbour_test"),
    Step(G2, "zpool"),
    Step(G2, "fusion_route"),
    Step(G2, "head_rule"),
    Step(G2, "threeway"),
    Step(G2, "groupD"),
    Step(G2, "crawler_eval"),
    Step(G2, "strong_models"),
    # Group 5
    Step(G5, "e2e_big", llm=True, writes=("e2e_big_answers.json",)),
    Step(G5, "e2e_big_score", env="hf"),
    # Group 2
    Step(G2, "local_ctx"),
    # Group 6
    Step(G6, "cost_bench"),
    # Group 2 (big_j3 builds the jina-v3 caches that std_pipeline_prep loads)
    Step(G2, "big_j3"),
    Step(G2, "corpus_select"),
    Step(G2, "validate_rule"),
    # Group 4
    Step(G4, "qes_chunker", ("J2s", "J3")),
    # Group 3 (std_pipeline_prep reads the e2e_rag answers of Group 5)
    Step(G3, "std_pipeline_prep"),
    Step(G3, "std_pipeline", env="hf"),
    # Group 5
    Step(G5, "std_pipeline_e2e", llm=True, writes=("std_pipeline_answers.json",)),
    Step(G5, "std_pipeline_score", env="hf"),
    Step(G5, "std_pipeline_e2e", ("2",), llm=True, writes=("std_pipeline2_answers.json",)),
    Step(G5, "std_pipeline_score", ("2",), env="hf"),
    Step(G5, "covid_drop", env="hf"),
    # Group 3
    Step(G3, "rerank_long", env="hf"),
    Step(G3, "stage_diag", env="hf"),
    Step(G3, "rerank_fusion", env="hf"),
    Step(G3, "rerank_fusion", ("1024",), env="hf"),
    # Group 5
    Step(G5, "e2e_more", ("top5",), env="hf"),
    Step(G5, "e2e_more", ("ask",), llm=True, writes=("e2e_more_answers.json",)),
    Step(G5, "e2e_more", ("score",), env="hf"),
    Step(G5, "e2e_more", ("ask", "n2"), llm=True, writes=("e2e_more_answers_n2.json",)),
    Step(G5, "e2e_more", ("score", "n2"), env="hf"),
    # Group 3
    Step(G3, "rerank_confirm", ("score",), env="hf"),
    Step(G3, "rerank_confirm", ("eval",), env="hf"),
    Step(G3, "dense_ablation", ("eval", "cache"), env="hf"),
    Step(G3, "dense_ablation", ("cand",), env="hf"),
    Step(G3, "dense_ablation", ("score",), env="hf"),
    Step(G3, "dense_ablation", ("eval", "all"), env="hf"),
    Step(G3, "dense_role", ("count",), env="hf"),
    Step(G3, "dense_role", ("score",), env="hf"),
    Step(G3, "dense_role", ("eval",), env="hf"),
    Step(G3, "dense_confirm_gte", ("count",), env="hf"),
    Step(G3, "dense_confirm_gte", ("score",), env="hf"),
    Step(G3, "dense_confirm_gte", ("eval",), env="hf"),
    # Group 6
    Step(G6, "latency_bench", ("encode",)),
    Step(G6, "latency_bench", ("retrieve",), env="hf"),
    Step(G6, "latency_bench", ("llm",), env="hf", llm=True, writes=("latency_bench_llm.json",)),
    Step(G6, "latency_bench", ("conn",), env="hf", llm=True, writes=("latency_bench_conn.json",)),
    Step(G6, "latency_bench", ("eval",), env="hf"),
    # Group 4 (chunk_robust reads the fusion / fusion2 results of Group 2)
    Step(G4, "chunk_robust", ("spans",)),
    Step(G4, "chunk_robust", ("run",)),
    Step(G4, "chunk_robust", ("eval",)),
    Step(G4, "chunk_rerank", ("dense",)),
    Step(G4, "chunk_rerank", ("score",), env="hf"),
    Step(G4, "chunk_rerank", ("eval",), env="hf"),
    Step(G4, "chunk_rerank_ext", ("score",), env="hf"),
    Step(G4, "chunk_rerank_ext", ("eval",), env="hf"),
    # Group 6
    Step(G6, "latency_light", ("encode",)),
    Step(G6, "latency_light", ("retrieve",), env="hf"),
    Step(G6, "latency_light", ("llm",), env="hf", llm=True, writes=("latency_light_llm.json",)),
    Step(G6, "latency_light", ("eval",), env="hf"),
    # Group 7
    Step(G7, "sitemb_eval", ("ctx=1536",), env="hf"),
    Step(G7, "frag_repro"),
    Step(G7, "beyondfinal_eval"),
    Step(G7, "n2_beyondfinal"),
    Step(G7, "n2_upgrades"),
    Step(G7, "autogate_fast"),
    # Group 3, added 2026-12 (locked before running): a fully commercial-use pipeline (bge-m3 dense) and two new datasets
    Step(G3, "dense_bgem3", ("encode",)),
    Step(G3, "dense_bgem3", ("score",), env="hf"),
    Step(G3, "dense_bgem3", ("eval",), env="hf"),
    Step(G3, "fresh_data", ("fetch",), env="hf"),
    Step(G3, "fresh_data", ("build",)),
    Step(G3, "fresh_data", ("encode",)),
    Step(G3, "fresh_data", ("score",), env="hf"),
    Step(G3, "fresh_data", ("eval",), env="hf"),
    # Group 3, added 2026-12 (locked before running): can TVR-Gate (no Cross-Encoder) replace TVR-Rerank on the 22 sets
    Step(G3, "gate_vs_rerank", ("cands",), env="hf"),
    Step(G3, "gate_vs_rerank", ("run",)),
    Step(G3, "gate_vs_rerank", ("eval",), env="hf"),
    # Group 4, added 2026-12 (locked before running): is N2 a better second view than late chunking
    Step(G4, "late_view", ("run",)),
    Step(G4, "late_view", ("eval",)),
]

GROUPS = list(GROUP_TITLES)


def step_number(step: Step) -> int | None:
    """1-based position of `step` in the full run order (None for an ad-hoc `script` call)."""
    return STEPS.index(step) + 1 if step in STEPS else None


# ---------------------------------------------------------------------- running


def interpreter(env: str, args: argparse.Namespace) -> list[str]:
    """Command prefix that starts Python inside environment `env`."""
    explicit = getattr(args, f"python_{env}") or os.environ.get(f"TVR_PYTHON_{env.upper()}")
    if explicit:
        return [explicit]
    if shutil.which("uv") is None and not args.dry_run:
        sys.exit(f"uv not found. Install uv, or pass --python-{env} PATH to a virtualenv's python.")
    return ["uv", "run", "--project", f"benchmarks/envs/{env}", "python"]  # relative to REPO_DIR (the cwd)


def command_for(step: Step, args: argparse.Namespace, extra: tuple = ()) -> list[str]:
    module = f"benchmarks.{step.group}.{step.script}"
    return [*interpreter(step.env, args), "-m", module, *step.args, *extra]


# Inputs no current script makes: the top-5 lists of G3 std_pipeline round 1 came from an earlier version of
# std_pipeline.py and the round-1 LLM answers were built on them (round 2, std_pipeline2_top5.json, is reproduced
# exactly). Readers: std_pipeline_e2e, e2e_more, covid_drop.
ARCHIVED_INPUTS = ("std_pipeline_top5.json",)


def run_steps(steps: list[Step], args: argparse.Namespace) -> None:
    child_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for name in ARCHIVED_INPUTS:
        if not (RESULTS_DIR / name).exists() and (ARCHIVE_DIR / name).exists() and not args.dry_run:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ARCHIVE_DIR / name, RESULTS_DIR / name)
            print(f"copy docs/results/{name} -> results/{name} (archived input, see ARCHIVED_INPUTS)")
    for i, step in enumerate(steps, 1):
        number = step_number(step)
        where = f"step {number:>2}  " if number else ""
        tag = f"[{i}/{len(steps)}] {where}{step.group}/{step.command_text}  ({step.env})"
        if step.llm and args.skip_llm:
            print(f"{tag}  -- skipped ({LLM_NOTE})")
            use_archived_llm_results(step, args)
            continue
        cmd = command_for(step, args)
        print(f"{tag}\n    $ {' '.join(cmd)}" + (f"\n    note: {LLM_NOTE}" if step.llm else ""), flush=True)
        if args.dry_run:
            continue
        result = subprocess.run(cmd, cwd=REPO_DIR, env=child_env)
        if result.returncode != 0:
            sys.exit(f"Step failed (exit {result.returncode}): {step.group}/{step.command_text}")


def use_archived_llm_results(step: Step, args: argparse.Namespace) -> None:
    """Instead of asking the LLM, copy the answers of the original run so later steps can still score them."""
    for name in step.writes:
        target, archived = RESULTS_DIR / name, ARCHIVE_DIR / name
        if target.exists():
            print(f"    keep existing results/{name}")
        elif not archived.exists():
            print(f"    WARNING: docs/results/{name} is missing; later steps that read it will fail")
        else:
            print(f"    copy docs/results/{name} -> results/{name} (answers of the original run)")
            if not args.dry_run:
                RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(archived, target)


def steps_from(start: str) -> list[Step]:
    """The run order from `start` on: a step number from `list`, or a script name (its first step)."""
    if start.isdigit():
        index = int(start) - 1
        if not 0 <= index < len(STEPS):
            sys.exit(f"--from {start}: steps are numbered 1-{len(STEPS)}. See `list`.")
    else:
        index = next((i for i, s in enumerate(STEPS) if s.script == start), None)
        if index is None:
            sys.exit(f"--from {start}: no step runs a script with that name. See `list`.")
    return STEPS[index:]


def resolve_group(name: str) -> str:
    for group in GROUPS:
        if name in (group, group[1], group.split("_", 1)[0]):  # "g3_std_pipeline", "3", "g3"
            return group
    sys.exit(f"Unknown group {name!r}. Choose one of: {', '.join(g.split('_', 1)[0] for g in GROUPS)}")


def find_script(name: str) -> tuple[str, list[Path]]:
    matches = sorted(BENCH_DIR.glob(f"*/{name}.py"))
    if not matches:
        sys.exit(f"No script named {name!r} under benchmarks/. Try `list`.")
    return matches[0].parent.name, matches


def run_single_script(name: str, script_args: list[str], args: argparse.Namespace) -> None:
    group, _ = find_script(name)
    known = [s for s in STEPS if s.script == name]
    # Pick the environment of the matching registered step (e.g. `chunk_rerank dense` -> jina).
    same_subcommand = [s for s in known if s.args[:1] == tuple(script_args[:1])]
    env = args.env or (same_subcommand or known or [Step(group, name)])[0].env
    step = Step(group, name, tuple(script_args), env=env)
    run_steps([step], args)


def print_list() -> None:
    for group in GROUPS:
        print(f"\n{GROUP_TITLES[group]}   (benchmarks/{group}/)")
        for step in [s for s in STEPS if s.group == group]:
            flag = "  [LLM]" if step.llm else ""
            print(f"  {step_number(step):>3}  {step.env:<4}  {step.command_text}{flag}")
    print(
        "\nThe number is the step's place in `all`. Numbers jump between groups because a step runs"
        "\nafter the steps (from any group) whose caches or result files it reads."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Two-View RAG experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("action", choices=["list", "data", "group", "all", "script"])
    parser.add_argument("target", nargs="?", help="group number/name for `group`, script name for `script`")
    parser.add_argument("--from", dest="start",
                        help="with `all`: start at this step number or script name, e.g. 37 or std_pipeline_prep")
    parser.add_argument("--to", dest="stop", type=int, help="with `all`: stop after this step number, e.g. 101")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--skip-llm", action="store_true",
                        help="skip steps that need LM Studio and reuse their archived answers from docs/results/")
    parser.add_argument("--env", choices=["hf", "jina"], help="with `script`: force the environment")
    parser.add_argument("--python-hf", help="python of an existing `hf` virtualenv (instead of uv)")
    parser.add_argument("--python-jina", help="python of an existing `jina` virtualenv (instead of uv)")
    # Anything the runner does not recognise (e.g. `run football` in `script chunk_robust run football`)
    # is passed on to the script.
    args, script_args = parser.parse_known_args()
    if script_args and args.action != "script":
        parser.error(f"unrecognized arguments: {' '.join(script_args)}")

    if args.action == "list":
        print_list()
    elif args.action == "data":
        run_steps([s for s in STEPS if s.group == G0], args)
    elif args.action == "group":
        if not args.target:
            parser.error("`group` needs a group, e.g. `group 3`")
        group = resolve_group(args.target)
        run_steps([s for s in STEPS if s.group == group], args)
    elif args.action == "all":
        steps = steps_from(args.start) if args.start else STEPS
        run_steps([s for s in steps if not args.stop or step_number(s) <= args.stop], args)
    elif args.action == "script":
        if not args.target:
            parser.error("`script` needs a script name, e.g. `script head_local`")
        run_single_script(args.target, script_args, args)


if __name__ == "__main__":
    main()
