from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter
from typing import Optional

import torch

from ..utils import add_path, REPO_PATH

with add_path(REPO_PATH):
    from torchbenchmark.util.env_check import is_staged_train_test
    from torchbenchmark.util.experiment.instantiator import (
        load_model,
        TorchBenchModelConfig,
    )
    from torchbenchmark.util.extra_args import TEST_STAGE
    from torchbenchmark.util.memory_allocator import AllocatorHooks
    from torchbenchmark.util.model import BenchmarkModel


@dataclass
class EventPair:
    start_event: Optional[torch.cuda.Event] = None
    end_event: Optional[torch.cuda.Event] = None
    cpu_elapsed_ms: float = 0.0

    def elapsed_time(self) -> float:
        # Eval and models without an optimizer skip entire stages.
        if self.start_event is None:
            return self.cpu_elapsed_ms
        return self.start_event.elapsed_time(self.end_event)


@dataclass
class IterationEventPairs:
    all_event_pair: EventPair = field(default_factory=EventPair)
    forward_event_pair: EventPair = field(default_factory=EventPair)
    backward_event_pair: EventPair = field(default_factory=EventPair)
    optimize_event_pair: EventPair = field(default_factory=EventPair)


_current_events = ContextVar("allocator_iteration_events")


@contextmanager
def _record(name, use_cuda):
    pair = getattr(_current_events.get(), f"{name}_event_pair")
    if not use_cuda:
        start = perf_counter()
        try:
            yield
        finally:
            pair.cpu_elapsed_ms = (perf_counter() - start) * 1000
        return

    pair.start_event = torch.cuda.Event(enable_timing=True)
    pair.end_event = torch.cuda.Event(enable_timing=True)
    pair.start_event.record()
    try:
        yield
    finally:
        pair.end_event.record()


def load_model_with_memory_allocator(
    config: TorchBenchModelConfig, hooks: Optional[AllocatorHooks] = None
) -> BenchmarkModel:
    model = load_model(config)
    use_cuda = torch.device(config.device).type == "cuda"
    model.add_context(partial(_record, "all", use_cuda), TEST_STAGE.ALL)
    # BenchmarkModel.invoke() runs eval inside ALL, without staged train contexts.
    stages = {"forward": TEST_STAGE.ALL}
    if model.test == "train":
        stages = {
            "forward": TEST_STAGE.FORWARD,
            "backward": TEST_STAGE.BACKWARD,
            "optimize": TEST_STAGE.OPTIMIZER,
        }
    for name, stage in stages.items():
        model.add_context(partial(_record, name, use_cuda), stage)
        if hooks is not None:
            model.add_context(partial(hooks.stage, name), stage)
    return model


def run_model_train_with_memory_allocator(
    model: BenchmarkModel,
    hooks: Optional[AllocatorHooks] = None,
    index: int = 0,
    phase: str = "measure",
) -> IterationEventPairs:
    """Time one staged training or evaluation iteration in milliseconds."""
    if not isinstance(model, BenchmarkModel):
        raise ValueError(f"Expected BenchmarkModel, get type: {type(model)}")
    if model.test == "train":
        if not is_staged_train_test(model) or getattr(model, "train", None) is not None:
            raise ValueError(f"Model {model.name} does not support staged train test.")
    elif model.test != "eval":
        raise ValueError(f"Expected train or eval, got {model.test}")

    events = IterationEventPairs()
    token = _current_events.set(events)
    try:
        with hooks.iteration(index, phase, model.test) if hooks else nullcontext():
            model.invoke()
    finally:
        _current_events.reset(token)
    return events
