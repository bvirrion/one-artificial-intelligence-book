import asyncio
import contextlib


async def stream(generate, send, max_buffered):
    """Pass tokens from the async generator generate() to send() through a
    bounded queue: a slow client pauses generation, a client that leaves
    (send raises) cancels it, and a failure of generation reaches the caller."""
    q = asyncio.Queue(max_buffered)

    async def produce():
        try:  # aclosing: a cancelled producer closes the generator now, not at shutdown
            async with contextlib.aclosing(generate()) as tokens:
                async for token in tokens:
                    await q.put(token)  # waits while the client is behind
        except Exception as e:  # noqa: BLE001  (handed to the consumer)
            await q.put(e)
            return
        await q.put(None)

    task = asyncio.create_task(produce())
    try:
        while (item := await q.get()) is not None:
            if isinstance(item, Exception):
                raise item
            await send(item)
    finally:
        task.cancel()  # a no-op if it has finished; stops it if the client left
        with contextlib.suppress(asyncio.CancelledError):
            await task
