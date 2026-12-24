"""The ``triage-bench`` command line."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from triage_bench.classifiers.llm import Runner
from triage_bench.config import Config
from triage_bench.llm.base import LLMError, LLMRequest, LLMResponse
from triage_bench.llm.client import LLMClient

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Fetch datasets.")
replies_app = typer.Typer(no_args_is_help=True, help="Reply drafting.")
demo_app = typer.Typer(no_args_is_help=True, help="Demo helpers.")
risk_app = typer.Typer(no_args_is_help=True, help="Complaints and vulnerability.")
app.add_typer(data_app, name="data")
app.add_typer(replies_app, name="replies")
app.add_typer(demo_app, name="demo")
app.add_typer(risk_app, name="risk")


class LLMMode(StrEnum):
    live = "live"
    replay = "replay"
    auto = "auto"


@dataclass
class State:
    config: Config
    llm_mode: LLMMode


def _state(ctx: typer.Context) -> State:
    state: State = ctx.obj
    return state


@app.callback()
def main(
    ctx: typer.Context,
    llm_mode: Annotated[
        LLMMode, typer.Option(help="live: always call; replay: cache only; auto: cache then call.")
    ] = LLMMode.auto,
    root: Annotated[
        Path | None, typer.Option(help="Project root (defaults to $TRIAGE_HOME or the cwd).")
    ] = None,
) -> None:
    ctx.obj = State(config=Config(root), llm_mode=llm_mode)


@data_app.command("fetch")
def data_fetch(
    ctx: typer.Context,
    cfpb: Annotated[bool, typer.Option("--cfpb", help="Also fetch the CFPB sample.")] = False,
    from_dir: Annotated[
        Path | None, typer.Option(help="Copy Parquet files from a local dir (offline/tests).")
    ] = None,
) -> None:
    """Download Banking77 into data/banking77/."""
    from triage_bench.data import fetch_banking77

    cfg = _state(ctx).config
    hashes = fetch_banking77(cfg.paths.banking77, cfg.get("data.banking77_base_url"), from_dir)
    for name, digest in hashes.items():
        typer.echo(f"{name}  sha256={digest[:16]}…")
    if cfpb:
        from triage_bench.risk.cfpb import fetch_cfpb

        try:
            fetch_cfpb(
                cfg.paths.data / "cfpb" / "raw",
                cfg.paths.data / "cfpb",
                seed=cfg.seed,
                log=typer.echo,
            )
        except (FileNotFoundError, ValueError) as e:
            typer.secho(str(e), fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e


@app.command()
def train(
    ctx: typer.Context,
    model: Annotated[list[str] | None, typer.Option(help="tfidf_lr and/or embed_lr.")] = None,
) -> None:
    """Fit the non-LLM models (C tuned on validation) and save them to models/."""
    from triage_bench.pipeline import LOCAL_MODELS, train_local

    names = model or list(LOCAL_MODELS)
    bad = set(names) - set(LOCAL_MODELS)
    if bad:
        raise typer.BadParameter(f"not trainable: {sorted(bad)}")
    train_local(_state(ctx).config, names, log=typer.echo)


@app.command()
def evaluate(
    ctx: typer.Context,
    split: Annotated[str, typer.Option(help="val or test.")] = "val",
    models: Annotated[list[str] | None, typer.Option(help="Models to evaluate.")] = None,
    llm_sample: Annotated[
        int | None,
        typer.Option(help="LLM sample size per class (x 77). 0 = whole split. Test default 10."),
    ] = None,
    self_consistency: Annotated[
        bool, typer.Option(help="On val: compare stated confidence with self-consistency.")
    ] = True,
    budget: Annotated[
        float | None, typer.Option(help="Abort if the projected API-equivalent cost exceeds this.")
    ] = None,
    run_id: Annotated[str | None, typer.Option(help="Name of the LLM cache file to write.")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm LLM usage.")] = False,
) -> None:
    """Evaluate classifiers on a split and write the benchmark, McNemar and error reports."""
    from triage_bench.pipeline import (
        ALL_MODELS,
        LOCAL_MODELS,
        llm_sample_ids,
        predict_llm,
        predict_local,
        self_consistency_study,
        summarise,
    )

    if split not in ("val", "test"):
        raise typer.BadParameter("split must be val or test")
    state = _state(ctx)
    cfg = state.config
    names = models or list(LOCAL_MODELS)
    unknown = set(names) - set(ALL_MODELS)
    if unknown:
        raise typer.BadParameter(f"unknown models {sorted(unknown)}; choose from {ALL_MODELS}")
    local = [m for m in names if m in LOCAL_MODELS]
    llm = [m for m in names if m not in LOCAL_MODELS]
    live_test = split == "test" and state.llm_mode != LLMMode.replay
    if split == "test":
        from triage_bench.summary import validation_summary
        from triage_bench.testlock import retest_warning

        typer.echo(validation_summary(cfg))
        if not yes:
            typer.secho(
                "Test evaluation not started. Review the validation summary above; the test "
                "split is used once. Re-run with --yes to run it.",
                fg=typer.colors.YELLOW,
                err=True,
            )
            raise typer.Exit(1)
        warning = retest_warning(cfg.results_dir) if live_test else None
        if warning:
            typer.secho(warning, fg=typer.colors.RED, err=True)
    per_class = llm_sample
    if per_class is None:
        per_class = 0 if split == "val" else int(cfg.get("eval.llm_sample_per_class"))

    predict_local(cfg, split, local, log=typer.echo)
    if llm:
        with _llm_errors():
            client = make_llm_client(cfg, state.llm_mode.value, run_id)
            runner = gated_runner(client, yes, budget, cfg)
            ids = llm_sample_ids(cfg, split, per_class) if per_class > 0 else None
            predict_llm(cfg, split, llm, client, ids, runner, log=typer.echo)
            if split == "val" and self_consistency:
                self_consistency_study(cfg, llm, client, runner, log=typer.echo)
            client.cache.close()
            _print_usage(client)
    bench = summarise(cfg, split, names, llm, per_class)
    if live_test:
        from triage_bench.testlock import record_test_run

        record_test_run(cfg.results_dir, cfg.paths.root, names, state.llm_mode.value)
    typer.echo(_bench_summary(bench))


def make_llm_client(cfg: Config, mode: str, run_id: str | None) -> LLMClient:
    from triage_bench.llm.factory import make_client

    return make_client(cfg, mode, run_id)


def gated_runner(client: LLMClient, yes: bool, budget: float | None, cfg: Config) -> Runner:
    cap = float(budget if budget is not None else cfg.get("llm.budget_usd", 10.0))
    pilot = int(cfg.get("llm.pilot_calls", 20))

    def run(reqs: Sequence[LLMRequest]) -> list[LLMResponse | LLMError]:
        what = f"{reqs[0].task} ({reqs[0].template_version})" if reqs else "LLM calls"
        return client.gated_run(
            reqs,
            yes=yes,
            budget_usd=cap,
            pilot_calls=pilot,
            log=typer.echo,
            confirm=typer.confirm,
            what=what,
        )

    return run


@contextmanager
def _llm_errors() -> Iterator[None]:
    from triage_bench.llm.client import BudgetExceededError, UsageNotConfirmedError

    try:
        yield
    except (LLMError, UsageNotConfirmedError, BudgetExceededError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e


def _print_usage(client: LLMClient) -> None:
    u = client.usage.as_dict()
    typer.echo(
        f"LLM usage ({client.provider_name}/{client.model}): {u['live_calls']} live calls, "
        f"{u['cache_hits']} cache hits, {u['input_tokens']:,} input + "
        f"{u['output_tokens']:,} output tokens, ${u['api_equivalent_cost_usd']:.4f} "
        f"API-equivalent cost. Models: {', '.join(u['model_ids']) or '-'}."
    )


def _bench_summary(bench: object) -> str:
    import pandas as pd

    assert isinstance(bench, pd.DataFrame)
    lines = []
    for _, r in bench.iterrows():
        lines.append(
            f"{r['model']:<18} {r['sample']:<34} acc {100 * r['accuracy']:5.1f} "
            f"[{100 * r['accuracy_lo']:.1f}, {100 * r['accuracy_hi']:.1f}]  "
            f"macro-F1 {100 * r['macro_f1']:5.1f}  ECE {r['ece']:.3f}"
        )
    return "\n".join(lines)


@app.command()
def escalation(
    ctx: typer.Context,
    target_accuracy: Annotated[float | None, typer.Option(help="Accuracy target.")] = None,
) -> None:
    """Choose thresholds on validation, report consequences, and draw the figures."""
    from triage_bench.escalation_analysis import run_escalation
    from triage_bench.plots import make_all

    cfg = _state(ctx).config
    try:
        res = run_escalation(cfg, target_accuracy, log=typer.echo)
    except FileNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    val_dir = cfg.results_dir / "val"
    make_all(val_dir, val_dir / "figures", "val", res["target"])
    if (cfg.results_dir / "benchmark.csv").exists():
        make_all(cfg.results_dir, cfg.results_dir / "figures", "test", res["target"])


@replies_app.command("evaluate")
def replies_evaluate(
    ctx: typer.Context,
    n: Annotated[int | None, typer.Option(help="Validation messages to draft for.")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm real LLM usage.")] = False,
    budget: Annotated[float | None, typer.Option(help="Budget cap in USD.")] = None,
    run_id: Annotated[str | None, typer.Option(help="Name of the LLM cache file.")] = None,
) -> None:
    """Draft replies and judge their groundedness."""
    from triage_bench.replies_eval import run_replies, write_outputs

    state = _state(ctx)
    cfg = state.config
    client = make_llm_client(cfg, state.llm_mode.value, run_id or "replies-val")
    with _llm_errors():
        try:
            res = run_replies(
                cfg, client, gated_runner(client, yes, budget, cfg), n, log=typer.echo
            )
        except FileNotFoundError as e:
            typer.secho(str(e), fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e
    for path in write_outputs(cfg, res):
        typer.echo(f"Wrote {path}")
    m = res.metrics
    p = m["policy_invention_rate"]
    typer.echo(
        f"Policy invention rate: {100 * p['value']:.1f}% "
        f"[{100 * p['low']:.1f}, {100 * p['high']:.1f}] ({p['k']} of {p['n']}). "
        f"Human agreement: {m['human_agreement']['status']}."
    )
    _print_usage(client)


@risk_app.command("pool")
def risk_pool(
    ctx: typer.Context,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm real LLM usage.")] = False,
    force: Annotated[bool, typer.Option(help="Rebuild even if labels exist.")] = False,
    run_id: Annotated[str | None, typer.Option(help="Name of the LLM cache file.")] = None,
) -> None:
    """Build the 300-message vulnerability candidate pool (generates 100 synthetic messages)."""
    from triage_bench.risk.run import make_pool

    state = _state(ctx)
    cfg = state.config
    client = make_llm_client(cfg, state.llm_mode.value, run_id or "risk-pool")
    with _llm_errors():
        try:
            make_pool(cfg, client, gated_runner(client, yes, None, cfg), force, log=typer.echo)
        except (FileNotFoundError, FileExistsError) as e:
            typer.secho(str(e), fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e
    _print_usage(client)


@risk_app.command("evaluate")
def risk_evaluate(
    ctx: typer.Context,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm real LLM usage.")] = False,
    budget: Annotated[float | None, typer.Option(help="Budget cap in USD.")] = None,
    run_id: Annotated[str | None, typer.Option(help="Name of the LLM cache file.")] = None,
) -> None:
    """Complaint routing, the complaint flag and the vulnerability flag -> risk_eval.md."""
    from triage_bench.risk.run import run_risk

    state = _state(ctx)
    cfg = state.config
    client = make_llm_client(cfg, state.llm_mode.value, run_id or "risk")
    with _llm_errors():
        summary = run_risk(cfg, client, gated_runner(client, yes, budget, cfg), log=typer.echo)
    typer.echo(f"Wrote {cfg.results_dir / 'risk_eval.md'}")
    typer.echo(f"Vulnerability labels: {summary['vulnerability']['status']}.")
    _print_usage(client)


@app.command()
def report(ctx: typer.Context) -> None:
    """Regenerate results/*.md, figures, README tables and run_manifest.json (no LLM calls)."""
    from triage_bench.report import run_report

    cfg = _state(ctx).config
    try:
        for p in run_report(cfg, log=typer.echo):
            typer.echo(f"Wrote {p}")
    except FileNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e


@app.command()
def predict(ctx: typer.Context, message: str) -> None:
    """Classify one message with the free local path and show the escalation decision."""
    from triage_bench.triage import triage_message

    cfg = _state(ctx).config
    try:
        result = triage_message(cfg, message)
    except FileNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    typer.echo(f"Intent:     {result.intent} (confidence {result.confidence:.3f}, {result.model})")
    typer.echo("Top 3:      " + ", ".join(f"{n} {c:.2f}" for n, c in result.top3))
    typer.echo(f"Decision:   {result.decision.action.upper()}")
    for reason in result.decision.reasons:
        typer.echo(f"  - {reason}")


@app.command()
def verify(ctx: typer.Context) -> None:
    """Replay the committed cache, recompute all results and diff against results/."""
    from triage_bench.llm.client import CacheMissError
    from triage_bench.verify import run_verify

    cfg = _state(ctx).config
    try:
        ok = run_verify(cfg, log=typer.echo)
    except (FileNotFoundError, CacheMissError) as e:
        typer.secho(f"FAIL: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if not ok:
        raise typer.Exit(1)


@demo_app.command("precompute")
def demo_precompute(
    ctx: typer.Context,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm real LLM usage.")] = False,
    run_id: Annotated[str | None, typer.Option(help="Name of the LLM cache file.")] = None,
) -> None:
    """Run the full LLM pipeline on the 10 showcase examples; write app/cache/showcase.json."""
    from triage_bench.demo import export_head, precompute_showcase

    state = _state(ctx)
    cfg = state.config
    try:
        typer.echo(f"Wrote {export_head(cfg)}")
    except FileNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    client = make_llm_client(cfg, state.llm_mode.value, run_id or "showcase")
    with _llm_errors():
        payload = precompute_showcase(
            cfg, client, gated_runner(client, yes, None, cfg), log=typer.echo
        )
    typer.echo(
        f"Wrote app/cache/showcase.json ({len(payload['examples'])} examples, "
        f"${payload['api_equivalent_cost_usd']:.4f} API-equivalent)."
    )
    _print_usage(client)


@demo_app.command("export-model")
def demo_export_model(ctx: typer.Context) -> None:
    """Write the embed_lr head and threshold used by the hosted demo into app/model/."""
    from triage_bench.demo import export_head

    try:
        typer.echo(f"Wrote {export_head(_state(ctx).config)}")
    except FileNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e


if __name__ == "__main__":  # pragma: no cover
    app()
