"""Agent layer of the PMC x SHARP end-to-end 2x2 (PREREG sec. 3, 5, 7.3): the local LLM runner,
the SHARP gate/escalation wiring and the generation files the scorer reads.

Run from the experiment root:  python -m e2e.agent <command> --arm {qwen35_08b,llama3b}

  gen-A --set {R,N} [--limit K]   prompt A on the 1-best transcript       -> A_R | A_N
  gen-textoracle [--limit K]      prompt A on carrier + gold caption (R)  -> A_textoracle_R
  gate --set {R,N}                SHARP gate on the A outputs             -> gate_<set>,
                                                                             esc_prompts_<set>
  gen-B --set {R,N}               escalation prompt, plain-gate set       -> B_R | B_N
  equivalence                     local runner vs sharp_bridge.generate on 10 prompts
                                  -> RESULTS_DIR/gate_generation_equivalence.json

Every file is GEN_DIR/<arm>/<name>.jsonl. Generation rows: {uid, phase, prompt_hash, model_id,
output, n_prompt_tok, n_gen_tok, hit_cap, sec}. A rerun skips the uids already written; a written
row whose prompt_hash no longer matches its prompt is an error (never silently mixed). R N-bests
are read from NBEST_R_DIR/<uid>.json (e2e.asr), N N-bests from the manifest's nbest_path, both in
the SHARP cache format {"candidates": [{"text": ...}, ...]}.

SHARP code is reached only through e2e.sharp_bridge; torch and transformers are imported when a
model is loaded (once per command). `main` points HF_HOME at config.HF_HOME and sets
HF_DEACTIVATE_ASYNC_LOAD=1 (weights are loaded on one thread; see LOAD_ENVIRONMENT) unless the
caller set them.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from e2e import config, policy
from e2e.sharp_bridge import generate as sharp_generate
from e2e.sharp_bridge import vab, vab_colab_batch

SETS = ("R", "N")
PROGRESS_EVERY = 20
DEFAULT_DEVICE = "mps"  # the local/Colab difference in vab_colab_batch.generate (there: cuda)
EQUIVALENCE_PER_SET = 5
EXIT_INCOMPLETE = 2  # some item has no N-best yet; rerun once e2e.asr has finished

# Process environment defaults of `main`. transformers 5 loads weights on 4 worker threads unless
# HF_DEACTIVATE_ASYNC_LOAD is true. With device_map="mps", one qwen35_08b load hung for 20+ min
# (one worker thread spinning in torch's MPS copy kernel, same stack in two samples 20 min apart);
# with the flag set, 7 loads in a row finished in 21-31 s each. The flag changes how the weights
# are copied to the device, not their values.
LOAD_ENVIRONMENT = {"HF_HOME": str(config.HF_HOME), "HF_DEACTIVATE_ASYNC_LOAD": "1"}


class Job(NamedTuple):
    uid: str
    prompt: str


@dataclass(frozen=True)
class Generation:
    output: str
    n_prompt_tok: int
    n_gen_tok: int
    hit_cap: bool
    sec: float


class Runner(Protocol):
    def generate(self, prompt: str) -> Generation: ...


# --------------------------------------------------------------------------- local runner


class LocalRunner:
    """The per-prompt body of vab_colab_batch.generate (the greedy branch), one model load.

    Same loading (AutoTokenizer; AutoModelForCausalLM in fp16, or fp32 on cpu, on
    SHARP_SLU_DEVICE), single user turn through the chat template (enable_thinking=False for the
    THINKING_OFF models), greedy do_sample=False, pad_token_id=eos, tokens after the prompt
    decoded with skip_special_tokens=True and stripped. Added: token counts and the wall-clock of
    `model.generate` (accelerator synchronized around it). `hit_cap` is n_gen_tok >=
    max_new_tokens; the stop token counts as a generated token, so a completion that ends exactly
    at the cap is flagged too.
    """

    def __init__(self, arm: str, max_new_tokens: int = config.MAX_NEW_TOKENS) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_id = vab_colab_batch.MODELS[arm]
        self._max_new_tokens = max_new_tokens
        self._template_kwargs = (
            {"enable_thinking": False} if arm in vab_colab_batch.THINKING_OFF else {}
        )
        self._device = os.environ.get("SHARP_SLU_DEVICE", DEFAULT_DEVICE)
        dtype = torch.float16 if self._device != "cpu" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=dtype, device_map=self._device
        )
        self._model.eval()

    def _synchronize(self) -> None:
        if self._device == "mps":
            self._torch.mps.synchronize()

    def generate(self, prompt: str) -> Generation:
        messages = [{"role": "user", "content": prompt}]
        ids = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", **self._template_kwargs
        )
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        ids = ids.to(self._device)
        generation_kwargs = {
            "max_new_tokens": self._max_new_tokens,
            "do_sample": False,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        self._synchronize()
        started = time.perf_counter()
        with self._torch.inference_mode():
            out = self._model.generate(ids, **generation_kwargs)
        self._synchronize()
        sec = time.perf_counter() - started
        new_tokens = out[0][ids.shape[1] :]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        n_gen_tok = int(new_tokens.shape[0])
        return Generation(
            text, int(ids.shape[1]), n_gen_tok, n_gen_tok >= self._max_new_tokens, sec
        )


def release_accelerator() -> None:
    """Hand the accelerator memory of a finished model back before the next load."""
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# --------------------------------------------------------------------------- files


def phase_path(arm: str, name: str) -> Path:
    """GEN_DIR/<arm>/<name>.jsonl: a generation phase (A_R, ...) or a gate file."""
    return config.GEN_DIR / arm / f"{name}.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every row of a jsonl file that must exist and be intact (manifests, gate files)."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_generation_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of a generation file; [] before the first write. An unreadable line (a run killed
    mid-write) is skipped with a warning, and its uid is generated again."""
    if not path.is_file():
        return []
    rows, unreadable = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            unreadable += 1
    if unreadable:
        print(f"WARNING {path}: skipped {unreadable} unreadable line(s)", file=sys.stderr)
    return rows


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def dump_jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, default=repr) + "\n" for row in rows)


def _ends_with_newline(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return True
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) == b"\n"


# --------------------------------------------------------------------------- inputs


def load_manifest(set_name: str) -> list[dict[str, Any]]:
    return read_jsonl(config.RESULTS_DIR / f"manifest_{set_name}.jsonl")


def nbest_path(set_name: str, item: Mapping[str, Any]) -> Path:
    if set_name == "R":
        return config.NBEST_R_DIR / f"{item['uid']}.json"
    return Path(item["nbest_path"])


def load_candidates(path: Path, uid: str) -> list[dict[str, Any]] | None:
    """`candidates` of a cached N-best file; None while the file does not exist. A file that is
    not a NBEST_SIZE-best list for `uid` is an error, never skipped."""
    if not path.is_file():
        return None
    cached = json.loads(path.read_text(encoding="utf-8"))
    candidates = cached.get("candidates", [])
    if cached.get("utt_id", uid) != uid or len(candidates) != config.NBEST_SIZE:
        raise ValueError(f"{path} is not a {config.NBEST_SIZE}-best list for {uid}")
    return candidates


def transcripts_for(set_name: str, item: Mapping[str, Any]) -> list[str] | None:
    """The 5 transcripts the agent sees for one item (R: behind the carrier phrase); None while
    the item's N-best does not exist."""
    candidates = load_candidates(nbest_path(set_name, item), item["uid"])
    if candidates is None:
        return None
    if set_name == "R":
        return policy.r_transcripts(candidates, item["carrier"])
    return policy.n_transcripts(candidates)


def prompt_a(uid: str, transcript: str) -> str:
    """Prompt A: SHARP's official-BFCL prompt on one transcript, unchanged (PREREG sec. 3)."""
    return vab.build_bfcl_prompt(policy.record(uid), transcript)


def textoracle_prompt(item: Mapping[str, Any]) -> str:
    """Reference row: the gold caption, behind the item's carrier, as the only transcript."""
    return prompt_a(item["uid"], policy.with_carrier(item["carrier"], item["gold_caption"]))


# --------------------------------------------------------------------------- generation


class StaleRowError(RuntimeError):
    """A written generation row belongs to a different prompt than the one now built for its uid."""


def generate_phase(
    arm: str, phase: str, jobs: Sequence[Job], runner_factory: Callable[[], Runner]
) -> tuple[int, int]:
    """Generate every job whose uid is not yet in GEN_DIR/<arm>/<phase>.jsonl, appending one row
    per generation. The runner is built once, and only if something is pending. Returns
    (n_written, n_skipped)."""
    model_id = vab_colab_batch.MODELS[arm]
    path = phase_path(arm, phase)
    written = {row["uid"]: row["prompt_hash"] for row in read_generation_rows(path)}
    pending: list[tuple[Job, str]] = []
    for job in jobs:
        prompt_hash = vab.prompt_hash(job.prompt, model_id)
        if job.uid not in written:
            pending.append((job, prompt_hash))
        elif written[job.uid] != prompt_hash:
            raise StaleRowError(
                f"{path}: row for {job.uid} was generated from a different prompt; "
                "move the file away to regenerate the phase"
            )
    n_skipped = len(jobs) - len(pending)
    if not pending:
        print(f"[{arm}] {phase}: nothing to do ({n_skipped} already written)", flush=True)
        return 0, n_skipped

    runner = runner_factory()
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with path.open("a", encoding="utf-8") as handle:
        if not _ends_with_newline(path):
            handle.write("\n")
        for n_written, (job, prompt_hash) in enumerate(pending, start=1):
            generation = runner.generate(job.prompt)
            row = {
                "uid": job.uid,
                "phase": phase,
                "prompt_hash": prompt_hash,
                "model_id": model_id,
                "output": generation.output,
                "n_prompt_tok": generation.n_prompt_tok,
                "n_gen_tok": generation.n_gen_tok,
                "hit_cap": generation.hit_cap,
                "sec": round(generation.sec, 4),
            }
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if n_written % PROGRESS_EVERY == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"[{arm}] {phase}: {n_written}/{len(pending)} written "
                    f"({n_skipped} skipped), {elapsed:.0f} s, last call {generation.sec:.2f} s",
                    flush=True,
                )
    print(f"[{arm}] {phase}: done, {len(pending)} written, {n_skipped} skipped", flush=True)
    return len(pending), n_skipped


def exit_code(missing: Sequence[str]) -> int:
    """0, or EXIT_INCOMPLETE after naming the items that had no N-best."""
    if not missing:
        return 0
    print(
        f"INCOMPLETE: {len(missing)} item(s) have no N-best yet (e.g. {', '.join(missing[:3])}); "
        "rerun after e2e.asr has finished",
        file=sys.stderr,
    )
    return EXIT_INCOMPLETE


def local_runner_factory(arm: str) -> Callable[[], Runner]:
    return lambda: LocalRunner(arm)


def gen_a(arm: str, set_name: str, limit: int | None) -> int:
    jobs, missing = [], []
    for item in load_manifest(set_name)[:limit]:
        transcripts = transcripts_for(set_name, item)
        if transcripts is None:
            missing.append(item["uid"])
        else:
            jobs.append(Job(item["uid"], prompt_a(item["uid"], transcripts[0])))
    generate_phase(arm, f"A_{set_name}", jobs, local_runner_factory(arm))
    return exit_code(missing)


def gen_textoracle(arm: str, limit: int | None) -> int:
    jobs = [Job(item["uid"], textoracle_prompt(item)) for item in load_manifest("R")[:limit]]
    generate_phase(arm, "A_textoracle_R", jobs, local_runner_factory(arm))
    return 0


# --------------------------------------------------------------------------- gate, B


def _parse_record(parse: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A parsed call as JSON: positional args (int keys) become string keys."""
    if parse is None:
        return None
    return {
        "name": parse["name"],
        "args": {str(key): value for key, value in parse["args"].items()},
    }


def _decision(gate: Mapping[str, Any]) -> dict[str, Any]:
    return {"escalate": gate["escalate"], "reasons": gate["reasons"]}


def gate_item(
    a_row: Mapping[str, Any], transcripts: Sequence[str], model_id: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(gate row, escalation-prompt row or None) of one item, from its stored A row."""
    uid, a_raw = a_row["uid"], a_row["output"]
    if a_row["prompt_hash"] != vab.prompt_hash(prompt_a(uid, transcripts[0]), model_id):
        raise StaleRowError(f"A row for {uid} was generated from a different prompt")
    rec = policy.record(uid)
    plain = policy.gate(a_raw, rec, transcripts, decline_aware=False)
    a1 = policy.gate(a_raw, rec, transcripts, decline_aware=True)
    if a1["escalate"] and not plain["escalate"]:
        raise RuntimeError(f"{uid}: the A1 gate escalates but the plain gate does not")
    gate_row = {
        "uid": uid,
        "parse_A": _parse_record(vab.parse_tool_call(a_raw)),
        "plain": _decision(plain),
        "a1": _decision(a1),
    }
    if not plain["escalate"]:
        return gate_row, None
    prompt = policy.escalation_prompt(rec, transcripts, a_raw)
    return gate_row, {
        "uid": uid,
        "prompt_hash": vab.prompt_hash(prompt, model_id),
        "prompt": prompt,
    }


def gate_set(arm: str, set_name: str) -> int:
    """Gate every item that has an A output; the escalation prompts cover the plain-gate set, a
    superset of the A1 set (PREREG sec. 3). Both files are rewritten whole (a pure function of the
    A outputs and the N-bests)."""
    model_id = vab_colab_batch.MODELS[arm]
    a_rows = {row["uid"]: row for row in read_generation_rows(phase_path(arm, f"A_{set_name}"))}
    gate_rows, escalation_rows, missing = [], [], []
    for item in load_manifest(set_name):
        a_row = a_rows.get(item["uid"])
        if a_row is None:
            missing.append(item["uid"])
            continue
        transcripts = transcripts_for(set_name, item)
        if transcripts is None:
            raise FileNotFoundError(f"A row exists for {item['uid']} but its N-best does not")
        gate_row, escalation_row = gate_item(a_row, transcripts, model_id)
        gate_rows.append(gate_row)
        if escalation_row is not None:
            escalation_rows.append(escalation_row)
    write_text_atomic(phase_path(arm, f"gate_{set_name}"), dump_jsonl(gate_rows))
    write_text_atomic(phase_path(arm, f"esc_prompts_{set_name}"), dump_jsonl(escalation_rows))
    n_a1 = sum(row["a1"]["escalate"] for row in gate_rows)
    print(
        f"[{arm}] gate {set_name}: {len(gate_rows)} gated, {len(escalation_rows)} plain-gate "
        f"escalations, {n_a1} A1 escalations, {len(missing)} without an A output",
        flush=True,
    )
    return 0


def gen_b(arm: str, set_name: str) -> int:
    model_id = vab_colab_batch.MODELS[arm]
    jobs = []
    for row in read_jsonl(phase_path(arm, f"esc_prompts_{set_name}")):
        if vab.prompt_hash(row["prompt"], model_id) != row["prompt_hash"]:
            raise StaleRowError(f"escalation prompt of {row['uid']} does not match its hash")
        jobs.append(Job(row["uid"], row["prompt"]))
    generate_phase(arm, f"B_{set_name}", jobs, local_runner_factory(arm))
    return 0


# --------------------------------------------------------------------------- equivalence


def equivalence_jobs() -> list[Job]:
    """PREREG sec. 7.3: the first 5 N items on prompt A and the first 5 R items as text-oracle
    prompts."""
    jobs = []
    for item in load_manifest("N")[:EQUIVALENCE_PER_SET]:
        transcripts = transcripts_for("N", item)
        if transcripts is None:
            raise FileNotFoundError(f"no N-best for {item['uid']}")
        jobs.append(Job(item["uid"], prompt_a(item["uid"], transcripts[0])))
    jobs.extend(
        Job(item["uid"], textoracle_prompt(item))
        for item in load_manifest("R")[:EQUIVALENCE_PER_SET]
    )
    return jobs


def equivalence_report(
    arm: str,
    device: str,
    jobs: Sequence[Job],
    sharp_outputs: Mapping[str, str],
    local_outputs: Mapping[str, str],
) -> dict[str, Any]:
    """The comparison of the two generation paths, output by output, byte for byte."""
    mismatches = [
        {
            "uid": job.uid,
            "sharp_generate": sharp_outputs[job.uid],
            "local_runner": local_outputs[job.uid],
        }
        for job in jobs
        if sharp_outputs[job.uid] != local_outputs[job.uid]
    ]
    return {
        "arm": arm,
        "model_id": vab_colab_batch.MODELS[arm],
        "device": device,
        "max_new_tokens": config.MAX_NEW_TOKENS,
        "n": len(jobs),
        "n_equal": len(jobs) - len(mismatches),
        "pass": not mismatches,
        "mismatches": mismatches,
        "outputs": [{"uid": job.uid, "output": sharp_outputs[job.uid]} for job in jobs],
    }


def run_sharp_generate(arm: str, jobs: Sequence[Job]) -> dict[str, str]:
    """{uid: output} of `sharp_bridge.generate` (vab_colab_batch.generate) on the jobs."""
    model_id = vab_colab_batch.MODELS[arm]
    prompts = [
        {
            "utt_id": job.uid,
            "prompt": job.prompt,
            "prompt_hash": vab.prompt_hash(job.prompt, model_id),
        }
        for job in jobs
    ]
    with tempfile.TemporaryDirectory() as scratch:
        output_path = Path(scratch) / "sharp_generate.jsonl"
        sharp_generate(prompts, arm, str(output_path), max_new_tokens=config.MAX_NEW_TOKENS)
        return {row["utt_id"]: row["output"] for row in read_jsonl(output_path)}


def equivalence(arm: str) -> int:
    """Run `sharp_bridge.generate` and the local runner on the same prompts, same device, and
    compare the outputs. Writes RESULTS_DIR/gate_generation_equivalence.json; returns 1 (and names
    the first mismatch) unless every output is byte-identical."""
    device = os.environ.setdefault("SHARP_SLU_DEVICE", DEFAULT_DEVICE)
    jobs = equivalence_jobs()
    sharp_outputs = run_sharp_generate(arm, jobs)
    release_accelerator()
    runner = LocalRunner(arm)
    local_outputs = {job.uid: runner.generate(job.prompt).output for job in jobs}

    report = equivalence_report(arm, device, jobs, sharp_outputs, local_outputs)
    write_text_atomic(
        config.RESULTS_DIR / "gate_generation_equivalence.json", json.dumps(report, indent=2) + "\n"
    )
    print(f"[{arm}] equivalence: {report['n_equal']}/{report['n']} byte-identical", flush=True)
    if report["mismatches"]:
        print(f"FIRST MISMATCH: {json.dumps(report['mismatches'][0], indent=2)}", file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------- cli


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m e2e.agent", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str, flags: str = "", default_arm: str | None = None) -> None:
        """`flags`: "s" adds --set {R,N}, "l" adds --limit K."""
        command = commands.add_parser(name, help=help_text)
        arm_choices = sorted(config.BACKBONES)
        command.add_argument(
            "--arm", choices=arm_choices, default=default_arm, required=default_arm is None
        )
        if "s" in flags:
            command.add_argument("--set", dest="set_name", choices=SETS, required=True)
        if "l" in flags:
            command.add_argument(
                "--limit", type=positive_int, default=None, help="only the first K manifest items"
            )

    add("gen-A", "prompt A on the 1-best transcript", "sl")
    add("gen-textoracle", "prompt A on carrier + gold caption (R)", "l")
    add("gate", "SHARP gate on the A outputs; writes the escalation prompts", "s")
    add("gen-B", "generate on the escalation prompts", "s")
    add(
        "equivalence",
        "local runner vs sharp_bridge.generate (PREREG 7.3)",
        default_arm="qwen35_08b",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name, value in LOAD_ENVIRONMENT.items():
        os.environ.setdefault(name, value)
    if args.command == "gen-A":
        return gen_a(args.arm, args.set_name, args.limit)
    if args.command == "gen-textoracle":
        return gen_textoracle(args.arm, args.limit)
    if args.command == "gate":
        return gate_set(args.arm, args.set_name)
    if args.command == "gen-B":
        return gen_b(args.arm, args.set_name)
    return equivalence(args.arm)


if __name__ == "__main__":
    raise SystemExit(main())
