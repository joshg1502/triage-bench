"""The ``triage-bench`` command line."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from triage_bench.config import Config

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Fetch datasets.")
replies_app = typer.Typer(no_args_is_help=True, help="Reply drafting.")
demo_app = typer.Typer(no_args_is_help=True, help="Demo helpers.")
app.add_typer(data_app, name="data")
app.add_typer(replies_app, name="replies")
app.add_typer(demo_app, name="demo")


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


def _not_yet(stage: int) -> None:
    typer.secho(f"Not implemented yet (build stage {stage}).", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(2)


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
        _not_yet(7)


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
        int | None, typer.Option(help="LLM sample size per class (x 77 messages).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm LLM usage.")] = False,
) -> None:
    """Evaluate classifiers on a split and write the benchmark, McNemar and error reports."""
    from triage_bench.pipeline import LOCAL_MODELS, predict_local, summarise

    if split not in ("val", "test"):
        raise typer.BadParameter("split must be val or test")
    state = _state(ctx)
    cfg = state.config
    names = models or list(LOCAL_MODELS)
    local = [m for m in names if m in LOCAL_MODELS]
    llm = [m for m in names if m not in LOCAL_MODELS]
    if llm:
        _not_yet(3)
    if split == "test":
        _not_yet(5)
    predict_local(cfg, split, local, log=typer.echo)
    bench = summarise(cfg, split, names, llm, llm_sample)
    typer.echo(_bench_summary(bench))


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
    """Choose the escalation threshold on validation and report its consequences."""
    _not_yet(4)


@replies_app.command("evaluate")
def replies_evaluate(
    ctx: typer.Context,
    n: Annotated[int | None, typer.Option(help="Validation messages to draft for.")] = None,
    yes: Annotated[bool, typer.Option("--yes")] = False,
) -> None:
    """Draft replies and judge their groundedness."""
    _not_yet(6)


@app.command()
def report(ctx: typer.Context) -> None:
    """Regenerate results/*.md, figures and README tables."""
    _not_yet(9)


@app.command()
def predict(ctx: typer.Context, message: str) -> None:
    """Classify one message and show the escalation decision."""
    _not_yet(4)


@app.command()
def verify(ctx: typer.Context) -> None:
    """Replay the committed cache, recompute all results and diff against results/."""
    _not_yet(9)


@demo_app.command("precompute")
def demo_precompute(
    ctx: typer.Context, yes: Annotated[bool, typer.Option("--yes")] = False
) -> None:
    """Run the full LLM pipeline on the showcase examples."""
    _not_yet(8)


if __name__ == "__main__":  # pragma: no cover
    app()
