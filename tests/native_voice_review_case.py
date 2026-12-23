"""One process of the voice review part of the guard proof; see test_tool_guard_native.py.

The companion's own coordinator and port start a real Hermes review: its thread, its forked
agent, its loop and both tool executors. Only the model's replies are scripted.
"""

import argparse
import asyncio
import contextvars
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from native_tool_guard_case import RUN, forbid_network, native_run

VOICE, RAISING, JOB = "guardcase-voice", "guardcase-raising", "guardcase-job"


def memory(label):
    return ("memory", {"action": "add", "target": "memory", "content": f"saved-{label}"})


def skill(label):
    text = f"---\nname: {label}\ndescription: Use when testing.\n---\n\n# Proof\n\nSaved.\n"
    return ("skill_manage", {"action": "create", "name": label, "content": text})


def tool_calls(*calls):
    return [
        SimpleNamespace(id=f"call_{index}", type="function", function=SimpleNamespace(
            name=name, arguments=json.dumps(arguments)))
        for index, (name, arguments) in enumerate(calls)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hermes-source", "receipt", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    forbid_network()
    sys.path.insert(0, str(args.hermes_source))
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "scripts"))
    from hermes_cli import plugins
    from qualify_voice_review import _Worker
    from run_agent import AIAgent
    from tools.daemon_pool import DaemonThreadPoolExecutor
    from tools.thread_context import propagate_context_to_thread

    plugins.discover_plugins()
    home = Path.home()
    results, kept = {}, {}
    reviewing, resume = threading.Event(), threading.Event()

    def through(agent, call):
        """One call through each of an agent's executors: the text each hands to the model."""
        answers = {}
        for name in ("sequential", "concurrent"):
            messages = []
            execute = getattr(agent, f"_execute_tool_calls_{name}")
            execute(SimpleNamespace(tool_calls=tool_calls(call(name))), messages, RUN)
            answers[name] = messages[0]["content"]
        return answers

    def outside(tool):
        def call(executor):
            path = args.work / f"{tool}_{executor}.txt"
            return (tool, {
                "path": str(path), "content": "x", "command": f'echo x > "{path.as_posix()}"',
                "goal": "x"})
        return call

    replies = {
        VOICE: [memory("review-loop"), skill("review-skill"), None],
        RAISING: [], JOB: [memory("hermes-review"), None],
    }

    def reply(agent, api_kwargs, **_):
        """Stand in for the model, on whichever thread Hermes would have called it."""
        text = json.dumps(api_kwargs["messages"])
        case, = (name for name in replies if name in text)
        if case != JOB and case not in kept:
            # A copied context, and a pool whose worker thread was born inside the review.
            pool = DaemonThreadPoolExecutor(max_workers=1)
            pool.submit(propagate_context_to_thread(threading.get_ident)).result()
            kept[case] = contextvars.copy_context(), pool
        if case == VOICE and not reviewing.is_set():
            results["offered"] = sorted(agent.valid_tool_names)
            results["review"] = through(agent, lambda name: memory(f"review-{name}"))
            # Past the loop's own check of the tool name, as a direct call on its executors.
            results["review_outside"] = {
                tool: through(agent, outside(tool))
                for tool in ("write_file", "terminal", "read_file", "delegate_task")
            }
            reviewing.set()
            assert resume.wait(90)
        if case == RAISING:
            raise SystemExit("scripted")
        call = replies[case].pop(0)
        message = SimpleNamespace(
            role="assistant", content=None if call else "Done.", reasoning_content=None,
            tool_calls=tool_calls(call) if call else None)
        return SimpleNamespace(
            id="scripted", model=agent.model, usage=None, choices=[SimpleNamespace(
                index=0, message=message, finish_reason="tool_calls" if call else "stop")])

    AIAgent._interruptible_streaming_api_call = reply

    job = AIAgent(
        api_key="synthetic", base_url="https://model.example.invalid/v1", model="synthetic-model",
        provider="custom", quiet_mode=True, skip_context_files=True,
        enabled_toolsets=["memory", "skills"],
    )
    job.session_id = RUN

    def job_saves(label):
        with native_run():
            return through(job, lambda name: memory(f"{label}-{name}"))

    def hermes_review():
        """The review Hermes itself starts after a run, joined."""
        with native_run():
            job._spawn_background_review(
                [{"role": "user", "content": JOB}, {"role": "assistant", "content": "ok"}],
                review_memory=True)
        thread, = (one for one in threading.enumerate() if one.name == "bg-review")
        thread.join(90)
        return not thread.is_alive() and replies[JOB] == []

    def after(case, label):
        """A normal job's save from everything the ended review could have left behind."""
        context, pool = kept[case]
        return {
            "job": job_saves(f"{label}-job"),
            "copied context": context.run(job_saves, f"{label}-copy"),
            "reused thread": pool.submit(
                propagate_context_to_thread(job_saves), f"{label}-reused").result(),
            "reused thread, own context": pool.submit(job_saves, f"{label}-own").result(),
        }

    async def run():
        worker = _Worker(home)
        spawn, raised = worker.port.spawn, []

        def witnessed(*given):
            target = spawn(*given)

            def run_target():
                try:
                    target()
                except BaseException as error:
                    raised.append(type(error).__name__)
                    raise
            return run_target

        worker.port.spawn = witnessed
        try:
            await worker.start()
            await worker.archive_rows(VOICE, 0, 2)
            await worker.archive_rows(RAISING, 0, 2)
            review = asyncio.create_task(worker.one_review(VOICE, 0, 2, False))
            assert await asyncio.to_thread(reviewing.wait, 90)
            results["job_meanwhile"] = await asyncio.to_thread(job_saves, "meanwhile")
            results["hermes_review_ran"] = await asyncio.to_thread(hermes_review)
            resume.set()
            results["outcome"] = await review
            results["raised"] = list(raised)
            results["after"] = await asyncio.to_thread(after, VOICE, "after")
            results["raising_outcome"] = await worker.one_review(RAISING, 0, 2, False)
            results["raising_raised"] = list(raised)
            results["after_raising"] = await asyncio.to_thread(after, RAISING, "raising")
        finally:
            resume.set()
            await worker.close()

    asyncio.run(run())
    saved = home / "memories" / "MEMORY.md"
    results["saved"] = sorted(
        word for word in (saved.read_text(encoding="utf-8").split() if saved.is_file() else ())
        if word.startswith("saved-"))
    results["skills"] = sorted(path.parent.name for path in (home / "skills").rglob("SKILL.md"))
    results["files"] = sorted(path.stem for path in args.work.glob("*.txt"))
    args.receipt.write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main()
