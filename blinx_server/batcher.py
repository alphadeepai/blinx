from __future__ import annotations

import asyncio
import time
from collections import namedtuple
from typing import Callable, List, Any, Optional
from async_batcher.batcher import AsyncBatcher

# Core representations matching paligemma2/server.py
Sample = namedtuple("Sample", ["data", "task_type", "lora_name", "job_id", "mode", "extra"])
Sample.__new__.__defaults__ = (None, None, "zero_adapter", None, "realtime", {})

Batch = namedtuple("Batch", ["samples", "job_type"])


class MainBatcher(AsyncBatcher):
    """Main execution gate: processes one batch at a time with concurrency=1,

    preventing simultaneous accelerator access between inference and fine-tuning.
    """

    def __init__(
        self,
        inference_fn: Callable[[List[Sample]], List[Any]],
        fine_tune_fn: Callable[..., Any],
        **kwargs,
    ):
        super().__init__(concurrency=1, max_batch_size=-1, **kwargs)
        self.inference_fn = inference_fn
        self.fine_tune_fn = fine_tune_fn

    def process_batch(self, batch: List[Batch]) -> List[Any]:
        results = []
        for b in batch:
            start_time = time.time()
            if b.job_type == "inference":
                res = self.inference_fn(b.samples)
            elif b.job_type == "fine_tune":
                res = []
                for s in b.samples:
                    ft_payload = s.data if hasattr(s, "data") else s
                    if isinstance(ft_payload, dict):
                        res.append(self.fine_tune_fn(**ft_payload))
                    else:
                        res.append(self.fine_tune_fn(ft_payload))
            else:
                raise ValueError(f"Unknown job_type in batch: {b.job_type}")
            duration = time.time() - start_time
            print(f"[MainBatcher] Finished {b.job_type} batch (size={len(b.samples)}) in {duration:.3f}s")
            results.append(res)
        return results


class InferenceBatcher(AsyncBatcher):
    """Batches individual incoming inference requests up to max_batch_size or max_queue_time."""

    def __init__(self, main_batcher: MainBatcher, **kwargs):
        super().__init__(**kwargs)
        self.main_batcher = main_batcher

    async def process_batch(self, batch: List[Sample]) -> List[Any]:
        return await self.main_batcher.process(Batch(job_type="inference", samples=batch))


class FinetuneBatcher(AsyncBatcher):
    """Queues fine-tuning jobs to execute via the MainBatcher."""

    def __init__(self, main_batcher: MainBatcher, **kwargs):
        kwargs.setdefault("concurrency", 1)
        kwargs.setdefault("max_batch_size", -1)
        super().__init__(**kwargs)
        self.main_batcher = main_batcher

    async def process_batch(self, batch: List[Any]) -> List[Any]:
        return await self.main_batcher.process(Batch(job_type="fine_tune", samples=batch))
