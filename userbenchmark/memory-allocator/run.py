import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from ..utils import add_path, dump_output, get_output_json, REPO_PATH

from . import add_memory_args, DEFAULT_MAX_ENTRIES, memory_report
from .train_with_memory_allocator import (
    IterationEventPairs,
    load_model_with_memory_allocator,
    run_model_train_with_memory_allocator,
)

with add_path(REPO_PATH):
    from torchbenchmark.util.experiment.instantiator import (
        list_models,
        TorchBenchModelConfig,
    )
    from torchbenchmark.util.memory_allocator import AllocatorHooks, install_allocator

BM_NAME = "memory-allocator"
DEFAULT_WARNUP_ITERATIONS = 3
DEFAULT_ITERATIONS = 15
DEFAULT_BATCH_SIZE = 4


@dataclass
class IterationDuration:
    all: float
    forward: float
    backward: float
    optimize: float

    @classmethod
    def from_events(cls, events: IterationEventPairs):
        return cls(
            all=events.all_event_pair.elapsed_time(),
            forward=events.forward_event_pair.elapsed_time(),
            backward=events.backward_event_pair.elapsed_time(),
            optimize=events.optimize_event_pair.elapsed_time(),
        )


def parse_args(args: List[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-a", 
        "--allocator", 
        type=Path, 
        default=None, 
        help="Path to the .so file of the memory allocator.",
    )
    parser.add_argument(
        "-mf", 
        "--malloc_func", 
        default="malloc", 
        type=str, 
        help="Memory allocation function name, default is malloc.",
    )
    parser.add_argument(
        "-ff", 
        "--free_func", 
        default="free", 
        type=str, 
        help="Memory release function name, default is free.",
    )
    parser.add_argument(
        "-b", 
        "--batch-size", 
        default=DEFAULT_BATCH_SIZE, 
        type=int, 
        help="Batch size for model running.",
    )
    parser.add_argument(
        "-i", 
        "--iterations", 
        default=DEFAULT_ITERATIONS, 
        type=int, 
        help="Number of iterations to run model stage test.",
    )
    parser.add_argument(
        "-wi", 
        "--warmup-iterations", 
        default=DEFAULT_WARNUP_ITERATIONS, 
        type=int, 
        help="Number of warm up iterations to run before model stage test.",
    )
    parser.add_argument(
        "-m", 
        "--model", 
        type=str, 
        required=True, 
        help="Specify the model to run",
    )
    parser.add_argument("-d", "--device", default="cuda", help="Specify the device.")
    parser.add_argument("-t", "--test", default="train", help="Specify the test.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument(
        "-o", 
        "--output", 
        default=None, 
        type=str, 
        help="The default output json file.",
    )
    add_memory_args(parser)
    args = parser.parse_args(args)
    if args.memory_consume_output is not None:
        if args.iterations <= 0:
            parser.error("--memory-consume-output requires at least one iteration")
        args.memory_consume_output = args.memory_consume_output.with_suffix(".json")
        if args.output and (
            Path(args.output).with_suffix(".json").resolve()
            == args.memory_consume_output.resolve()
        ):
            parser.error("--output and --memory-consume-output must use different files")
    return args


def run_model_with_memory_allocator(
    model_cfg: TorchBenchModelConfig,
    warmup_iterations: int,
    iterations: int,
    verbose: bool = False,
    memory_consume_output: Optional[Path] = None,
    hooks: Optional[AllocatorHooks] = None,
    *,
    save_snapshot: bool = True,
    max_snapshot_entries: int = DEFAULT_MAX_ENTRIES,
) -> Tuple[List[IterationEventPairs], ...]:
    model = load_model_with_memory_allocator(model_cfg, hooks)

    # 进行 warmup
    warmup_iteration_event_pairs: List[IterationEventPairs] = []
    for warmup_iteration in range(warmup_iterations):
        if verbose:
            print(f"[warmup iteration {warmup_iteration}/{warmup_iterations}] Running {model_cfg}")
        warmup_iteration_event_pairs.append(
            run_model_train_with_memory_allocator(model, hooks, warmup_iteration, "warmup")
        )

    # 实际运行
    iteration_event_pairs: List[IterationEventPairs] = []

    memory = nullcontext()
    if memory_consume_output is not None:
        memory = memory_report(
            memory_consume_output,
            model_cfg.name,
            model.batch_size,
            iterations,
            test=model_cfg.test,
            device=model_cfg.device,
            save_snapshot=save_snapshot,
            max_entries=max_snapshot_entries,
        )

    with memory as sample:
        for iteration in range(iterations):
            if verbose:
                print(f"[iteration {iteration}/{iterations}] Running {model_cfg}")
            iteration_event_pairs.append(
                run_model_train_with_memory_allocator(model, hooks, iteration, "measure")
            )
            if sample is not None:
                sample()

    return (warmup_iteration_event_pairs, iteration_event_pairs)

def run(args: List[str]):
    # 解析命令行
    args = parse_args(args)
    models = list_models()
    if args.model not in models:
        print(f"Error: Unknown model '{args.model}'.")
        print("Available models:")
        for m in models:
            print(f"  - {m}")
        sys.exit(1)

    # 生成要执行的配置
    model_cfg = TorchBenchModelConfig(
        name=args.model,
        device=args.device,
        test=args.test,
        batch_size=args.batch_size,
        extra_args=[],
        extra_env=None,
    )

    # 启动指定的 memory allocator
    hooks = install_allocator(args.allocator, args.malloc_func, args.free_func)

    # 运行模型
    warmup_iteration_event_pairs, iteration_event_pairs = run_model_with_memory_allocator(
        model_cfg,
        args.warmup_iterations,
        args.iterations,
        args.verbose,
        args.memory_consume_output,
        hooks,
        save_snapshot=not args.no_snapshot,
        max_snapshot_entries=args.max_snapshot_entries,
    )

    # 等待设备执行结束
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize(args.device)

    # 获取结果
    warmup_iteration_durations = [
        IterationDuration.from_events(events) for events in warmup_iteration_event_pairs
    ]
    iteration_durations = [
        IterationDuration.from_events(events) for events in iteration_event_pairs
    ]

    # 将结果转换成可输出格式
    result_for_output = {
        "allocator": str(args.allocator),
        "malloc_func": args.malloc_func,
        "free_func": args.free_func,
        "model_cfg": asdict(model_cfg),
        "warmup_iterations": args.warmup_iterations,
        "iterations": args.iterations,
        "result": {
            "warmup_iterations_total_duration": sum([warmup_iteration_duration.all for warmup_iteration_duration in warmup_iteration_durations]),
            "iterations_total_duration": sum([iteration_duration.all for iteration_duration in iteration_durations]),
            "warmup_iteration_durations": [asdict(warmup_iteration_duration) for warmup_iteration_duration in warmup_iteration_durations],
            "iteration_durations": [asdict(iteration_duration) for iteration_duration in iteration_durations],
        }
    }

    # 如果没有输出文件路径，那么就直接将结果输出到命令行
    if args.output is None:
        if args.verbose:
            print(result_for_output)
        return
    
    # 如果有输出文件路径，将结果保存到文件中
    output_json = get_output_json(BM_NAME, result_for_output)
    output = Path(args.output)
    if output.suffix != ".json":
        output = output.with_suffix(".json")
    output.parent.mkdir(exist_ok=True, parents=True)
    with open(output, "w") as f:
        json.dump(result_for_output, f, indent=4)
    dump_output(BM_NAME, output_json)
