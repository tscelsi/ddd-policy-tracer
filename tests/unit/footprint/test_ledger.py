"""Verify model calls are collected per run, across threads and tasks, never across runs."""

from __future__ import annotations

import asyncio

from ddd_policy_tracer.footprint import ModelCallUsage, collect_model_calls, record_model_call


def _usage(stage: str) -> ModelCallUsage:
    """Build a minimal call record."""
    return ModelCallUsage(stage=stage, provider="local", model="m")


def test_recording_outside_a_collector_is_a_no_op() -> None:
    """Let adapters record unconditionally, as in ingestion runs nobody is accounting for."""
    record_model_call(_usage("orphan"))
    with collect_model_calls() as calls:
        pass
    assert calls == []


def test_nested_collectors_each_receive_inner_calls() -> None:
    """Let an evaluation round and the run inside it both account for the same call."""
    with collect_model_calls() as outer:
        record_model_call(_usage("before"))
        with collect_model_calls() as inner:
            record_model_call(_usage("inside"))
    assert [call.stage for call in outer] == ["before", "inside"]
    assert [call.stage for call in inner] == ["inside"]


async def test_calls_in_worker_threads_and_tasks_reach_the_run_collector() -> None:
    """Follow the completion service's asyncio.to_thread and gather calls."""
    with collect_model_calls() as calls:
        await asyncio.to_thread(record_model_call, _usage("thread"))
        await asyncio.gather(
            asyncio.to_thread(record_model_call, _usage("task-a")),
            asyncio.to_thread(record_model_call, _usage("task-b")),
        )
    assert sorted(call.stage for call in calls) == ["task-a", "task-b", "thread"]


async def test_concurrent_runs_do_not_see_each_others_calls() -> None:
    """Keep two simultaneous requests' footprints separate."""

    async def run(stage: str) -> list[ModelCallUsage]:
        with collect_model_calls() as calls:
            await asyncio.sleep(0)
            await asyncio.to_thread(record_model_call, _usage(stage))
            await asyncio.sleep(0)
        return calls

    first, second = await asyncio.gather(run("first"), run("second"))
    assert [call.stage for call in first] == ["first"]
    assert [call.stage for call in second] == ["second"]
