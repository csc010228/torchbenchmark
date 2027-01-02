import argparse
import importlib
import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist
from torchbenchmark.util.e2emodel import E2EBenchmarkModel
from torchbenchmark.util.memory_allocator import install_allocator

from .trainer import Trainer

allocator_benchmark = importlib.import_module("userbenchmark.memory-allocator")


class ArgumentError(Exception):
    pass


class _RaisingParser(argparse.ArgumentParser):
    def error(self, message: str):
        raise ArgumentError(message)


class MemoryAllocatorTrainer(Trainer):
    def __init__(self, args, model_class, mode="SPMD", model_args=None):
        self.args = args
        self.model_args = model_args
        self.model_class = model_class
        self.mode = mode

        # 提取所需参数
        self.extract_model_args()

        # 指定的 memory allocator
        self.iteration_hooks = install_allocator(
            self.allocator, self.malloc_func, self.free_func
        )

        self.local_rank = int(os.getenv("LOCAL_RANK", -1))
        self.setup()

        extra_args = [
            "--distributed",
            self.args.distributed,
        ]
        extra_args.extend(self.model_args)

        # create model instance after Trainer setup, so that
        # visible devices won't be revised in model constructor
        self.e2e_benchmark: E2EBenchmarkModel = model_class(
            "train", batch_size=self.batch_size, extra_args=extra_args
        )

        expected_attrs = [
            "model",
            "optimizer",
            "train_dataloader",
            "accelerator",
            "run_contexts",
        ]
        assert all(attr in dir(self.e2e_benchmark) for attr in expected_attrs), (
            "Missing attributes in the input E2EBenchmarkModel implementation: "
            f"{[attr for attr in expected_attrs if attr not in dir(self.e2e_benchmark)]}"
        )

        self.rank = dist.get_rank()

    def _memory_context(self):
        path = self.memory_consume_output
        if path is None:
            return super()._memory_context()

        # 多机共享目录时，只有全局 rank 在所有节点间唯一。
        output = path.with_name(f"{path.stem}.rank{self.rank}.json")
        gpu = torch.cuda.get_device_properties(self.local_rank)
        # A shared adapter may expose several models from the same module.
        model_name = getattr(self.e2e_benchmark, "name", None)
        if not isinstance(model_name, str) or not model_name:
            model_name = self.model_class.__module__.rsplit(".", 1)[-1]
        return allocator_benchmark.memory_report(
            output,
            model_name,
            self.e2e_benchmark.batch_size,
            self.DEFAULT_MEASURE_ITERATIONS,
            device=f"cuda:{self.local_rank}",
            save_snapshot=not self.no_snapshot,
            max_entries=self.max_snapshot_entries,
            metadata={
                "rank": self.rank,
                "local_rank": self.local_rank,
                "world_size": dist.get_world_size(),
                "hostname": socket.gethostname(),
                "gpu": gpu.name,
                "gpu_uuid": str(gpu.uuid) if hasattr(gpu, "uuid") else None,
                "distributed": self.args.distributed,
            },
        )

    def extract_model_args(self):
        """
        Extract known args from model_args list, remove them from model_args,
        and apply them to self.
        """
        parser = _RaisingParser(add_help=False)
        parser.add_argument("-a",   "--allocator",    type=Path, default=None)
        parser.add_argument("-mf",  "--malloc-func",  type=str,  default=None)
        parser.add_argument("-ff",  "--free-func",    type=str,  default=None)
        parser.add_argument("-b",   "--batch-size",   type=int,  default=None)
        parser.add_argument("-i",   "--iterations",   type=int,  default=None)
        allocator_benchmark.add_memory_args(parser)

        parsed, self.model_args = parser.parse_known_args(self.model_args)

        # Validate allocator args: all or none
        allocator_args = {
            "--allocator":   parsed.allocator,
            "--malloc-func": parsed.malloc_func,
            "--free-func":   parsed.free_func,
        }
        provided = {k for k, v in allocator_args.items() if v is not None}
        missing  = {k for k, v in allocator_args.items() if v is None}

        if provided and missing:
            raise ArgumentError(
                f"Allocator args must all be specified or none. "
                f"Provided: {provided}, Missing: {missing}"
            )

        self.allocator    = parsed.allocator
        self.malloc_func  = parsed.malloc_func
        self.free_func    = parsed.free_func
        self.batch_size   = parsed.batch_size
        self.memory_consume_output = parsed.memory_consume_output
        self.no_snapshot = parsed.no_snapshot
        self.max_snapshot_entries = parsed.max_snapshot_entries
        if parsed.iterations is not None:
            if parsed.iterations < 1:
                raise ArgumentError("--iterations must be positive")
            self.DEFAULT_MEASURE_ITERATIONS = parsed.iterations


class OriginalTrainer(MemoryAllocatorTrainer):
    def __init__(self, args, model_class, mode="SPMD", model_args=None):
        super().__init__(args, model_class, mode=mode, model_args=model_args)
