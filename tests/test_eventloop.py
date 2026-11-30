import asyncio
import gc
import weakref

from ai_diffusion import eventloop


def test_run_retains_pending_task_until_it_completes():
    futures: list[weakref.ReferenceType[asyncio.Future[None]]] = []

    async def wait_for_signal():
        future = asyncio.get_running_loop().create_future()
        futures.append(weakref.ref(future))
        await future

    task_ref = weakref.ref(eventloop.run(wait_for_signal()))
    eventloop.process_python_events()
    gc.collect()

    assert task_ref() is not None
    future = futures[0]()
    assert future is not None
    future.set_result(None)
    eventloop.process_python_events()
    eventloop.process_python_events()
    assert task_ref() is None
