"""CPU tests for the hook ABI and both allocator benchmark loops."""

import ctypes
import gc
import importlib
import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torchbenchmark.util.memory_allocator import AllocatorHooks, install_allocator
from torchbenchmark.util.model import BenchmarkModel

runner = importlib.import_module("userbenchmark.memory-allocator.run")
training = importlib.import_module(
    "userbenchmark.memory-allocator.train_with_memory_allocator"
)
distributed = importlib.import_module(
    "torchbenchmark.util.distributed.memory-allocator-trainer"
)
trainer = importlib.import_module("torchbenchmark.util.distributed.trainer")


class _Model(BenchmarkModel):
    def __init__(self, test):
        self.test = test
        self.batch_size = 2
        self.num_batch = 1
        self.run_contexts = []
        self.forward_contexts = []
        self.backward_contexts = []
        self.optimizer_contexts = []
        self.model = torch.nn.Sequential(
            torch.nn.Linear(3, 2), torch.nn.ReLU(inplace=True)
        )
        self.opt = torch.optim.SGD(self.model.parameters(), lr=0.1)

    def __post__init__(self):
        pass

    def forward(self):
        return self.model(torch.ones(2, 3)).sum()

    def backward(self, loss):
        loss.backward()

    def optimizer_step(self):
        self.opt.step()

    def eval(self):
        with torch.no_grad():
            return self.forward()


def _recording_hooks(events, *names):
    def record(name):
        return lambda *args: events.append((name, *args))

    return AllocatorHooks({name: record(name) for name in names})


class TestAllocatorHooks(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "requires a C compiler")
    def test_optional_symbols_and_tensor_lifetime(self):
        source = """
        #include "allocator_hooks.h"
        #include <string.h>
        int events;
        static uint64_t tracked;
        void tb_iteration_begin(uint64_t i, const char *phase, const char *test, int64_t rank) {
            if (i == 3 && !strcmp(phase, "measure") && !strcmp(test, "eval") && rank == 5)
                events |= 1;
        }
        void tb_tensor_create(const tb_tensor_info *t) {
            if (t->ndim == 2 && t->shape[0] == 2 && t->shape[1] == 3 &&
                t->storage != t->data && t->nbytes == 24 &&
                !strcmp(t->device, "cpu") && !strcmp(t->dtype, "torch.float32")) {
                tracked = t->id;
                events |= 2;
            }
        }
        void tb_tensor_input(const tb_tensor_info *t) {
            if (tracked && tracked == t->id) events |= 4;
        }
        void tb_tensor_destroy(uint64_t id) {
            if (tracked == id) events |= 8;
        }
        """
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            torch.cuda.memory, "CUDAPluggableAllocator"
        ), patch.object(torch.cuda.memory, "change_current_allocator"):
            for name, code in (("empty", ""), ("some", source)):
                path = Path(tmp) / (name + ".so")
                subprocess.run(
                    ["cc", "-shared", "-fPIC", "-I", str(Path(__file__).parent),
                     "-x", "c", "-", "-o", str(path)],
                    input=code, text=True, check=True,
                )
                hooks = install_allocator(path, "alloc", "release")
                if name == "empty":
                    self.assertIsNone(hooks)
            flags = ctypes.c_int.in_dll(ctypes.CDLL(str(path)), "events")
            with hooks.iteration(3, "measure", "eval", 5):
                view = torch.ones(3, 3, dtype=torch.float32)[1:]
                view.sum()
                self.assertEqual(flags.value, 7)
            del view
            gc.collect()
            self.assertEqual(flags.value, 15)

    def test_train_and_eval(self):
        for test in ("train", "eval"):
            events = []
            hooks = _recording_hooks(
                events,
                "iteration_begin",
                "iteration_end",
                "forward_begin",
                "forward_end",
                "backward_begin",
                "backward_end",
                "optimize_begin",
                "optimize_end",
                "module_forward_begin",
                "module_backward_begin",
                "module_backward_end",
            )
            self.assertIsNone(hooks.dispatch)
            with patch.object(
                training, "load_model", return_value=_Model(test)
            ), patch.object(torch.cuda, "Event"):
                _, measured = runner.run_model_with_memory_allocator(
                    SimpleNamespace(test=test, device="cuda"), 1, 1, hooks=hooks
                )
            stages = [e[0] for e in events if not e[0].startswith("module_")]
            expected = ["iteration_begin", "forward_begin", "forward_end"]
            if test == "train":
                expected += [
                    "backward_begin", "backward_end", "optimize_begin", "optimize_end"
                ]
            else:
                duration = runner.IterationDuration.from_events(measured[0])
                self.assertEqual((duration.backward, duration.optimize), (0, 0))
            self.assertEqual(stages, (expected + ["iteration_end"]) * 2)
            self.assertEqual(
                events[0], ("iteration_begin", 0, b"warmup", test.encode(), 0)
            )
            self.assertEqual(
                events[-1], ("iteration_end", 0, b"measure", test.encode(), 0)
            )
            modules = [b"Sequential", b"Sequential.0", b"Sequential.1"]
            forwards = [e[2] for e in events if e[0] == "module_forward_begin"]
            self.assertEqual(forwards, modules * 2)
            for edge in ("begin", "end"):
                names = [e[2] for e in events if e[0] == "module_backward_" + edge]
                self.assertCountEqual(names, modules * 2 if test == "train" else [])

    def test_shared_module_and_leaf_gradients(self):
        events = []
        hooks = _recording_hooks(events, "module_backward_begin", "module_backward_end")
        layer = torch.nn.Linear(3, 3)
        x = torch.ones(2, 3, requires_grad=True)
        with hooks.iteration(0, "measure", "train"):
            loss = layer(layer(x)).sum()
            with hooks.stage("backward"):
                torch.autograd.grad(loss, x, retain_graph=True)
        self.assertCountEqual(
            [e[0] for e in events], ["module_backward_begin", "module_backward_end"] * 2
        )
        torch.autograd.grad(loss, x)
        self.assertEqual(len(events), 4)

    def test_exception_cleanup(self):
        events = []
        hooks = _recording_hooks(
            events, "iteration_end", "forward_end", "module_forward_end",
            "operator_begin", "operator_end",
        )
        module = torch.nn.Linear(3, 2)
        with self.assertRaises(RuntimeError):
            with hooks.iteration(0, "measure", "train"), hooks.stage("forward"):
                module(torch.ones(2, 4))
        self.assertEqual(
            [e[0] for e in events[-3:]],
            ["module_forward_end", "forward_end", "iteration_end"],
        )
        self.assertEqual(
            [e[1] for e in events if e[0] == "operator_begin"],
            [e[1] for e in events if e[0] == "operator_end"],
        )
        count = len(events)
        module(torch.ones(2, 3))
        self.assertEqual(len(events), count)

    def test_distributed_phases(self):
        events = []
        hooks = _recording_hooks(
            events, "iteration_begin", "forward_begin", "backward_begin", "optimize_begin"
        )
        model = _Model("train")
        benchmark = SimpleNamespace(
            name="tiny",
            run_contexts=[],
            model=model.model,
            optimizer=model.opt,
            batch_size=model.batch_size,
            train_dataloader=None,
            accelerator=None,
            next_batch=lambda: None,
            run_forward=lambda batch: model.forward(),
            run_backward=model.backward,
            run_optimizer_step=model.optimizer_step,
        )
        cls = distributed.MemoryAllocatorTrainer
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            output = Path(tmp) / "reports" / "memory.json"
            stack.enter_context(
                patch.object(distributed, "install_allocator", return_value=hooks)
            )
            stack.enter_context(patch.object(cls, "setup"))
            stack.enter_context(patch.dict("os.environ", LOCAL_RANK="1"))
            stack.enter_context(patch.object(trainer.dist, "get_rank", return_value=7))
            stack.enter_context(patch.object(trainer.dist, "get_world_size", return_value=8))
            stack.enter_context(patch.object(trainer.dist, "barrier"))
            stack.enter_context(patch.object(torch.cuda, "synchronize"))
            gpu = SimpleNamespace(name="test", uuid="test-uuid")
            stack.enter_context(
                patch.object(torch.cuda, "get_device_properties", return_value=gpu)
            )
            stack.enter_context(patch.object(torch.cuda, "reset_peak_memory_stats"))
            stats = stack.enter_context(patch.object(torch.cuda, "memory_stats"))
            stats.return_value = {"allocated_bytes.all.current": 2**20}
            history = stack.enter_context(
                patch.object(torch.cuda.memory, "_record_memory_history")
            )
            stack.enter_context(patch.object(trainer, "profile", return_value=nullcontext()))
            stack.enter_context(patch.object(trainer, "tensorboard_trace_handler"))
            event = stack.enter_context(patch.object(trainer, "Event"))
            event.return_value.elapsed_time.return_value = 1.0
            instance = cls(
                SimpleNamespace(distributed="ddp", profiler=True, job_dir=tmp),
                lambda *args, **kwargs: benchmark,
                model_args=[
                    "-a", "test.so", "-mf", "alloc", "-ff", "release", "-i", "1",
                    "--memory-consume-output", str(output), "--no-snapshot",
                ],
            )
            instance.measure()
            report = json.loads(output.with_name("memory.rank7.json").read_text())
            self.assertEqual(report["model"], "tiny")
            self.assertEqual(report["rank"], 7)
            self.assertEqual(report["local_rank"], 1)
            self.assertEqual(report["world_size"], 8)
            self.assertEqual(report["gpu_uuid"], "test-uuid")
            self.assertEqual(report["memory_timeline_mb"], [1.0])
            stats.assert_called_once_with("cuda:1")
            history.assert_not_called()
        expected = []
        for phase in (b"warmup", b"measure", b"profile"):
            expected.extend([
                ("iteration_begin", 0, phase, b"train", 7),
                ("forward_begin",), ("backward_begin",), ("optimize_begin",),
            ])
        self.assertEqual(events, expected)


class TestMemoryReport(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "report.json"

    def test_cpu_report(self):
        cfg = SimpleNamespace(name="tiny", test="eval", device="cpu")
        with patch.object(training, "load_model", return_value=_Model("eval")):
            _, events = runner.run_model_with_memory_allocator(
                cfg, 1, 2, memory_consume_output=self.output
            )
        self.assertGreater(events[0].forward_event_pair.elapsed_time(), 0)
        report = json.loads(self.output.read_text())
        self.assertEqual(report["iterations"], 2)
        self.assertGreater(report["throughput_samples_s"], 0)
        self.assertGreaterEqual(report["peak_cpu_mb"], 0)
        self.assertIsNone(report["peak_gpu_mb"])
        self.assertIsNone(report["snapshot_path"])

    @patch.object(torch, "cuda")
    def test_cuda_snapshot_and_timeline(self, cuda):
        mib = 1024**2
        cuda.memory_stats.side_effect = [
            {
                "allocated_bytes.all.current": current * mib,
                "allocated_bytes.all.peak": 6 * mib,
                "reserved_bytes.all.peak": 8 * mib,
            }
            for current in (3, 2)
        ]
        history = cuda.memory._record_memory_history

        def dump(path):
            history.assert_called_once_with(
                enabled="all", context="all", stacks="all", max_entries=42
            )
            Path(path).write_bytes(b"snapshot")

        cuda.memory._dump_snapshot.side_effect = dump
        with runner.memory_report(self.output, "tiny", 2, 2, max_entries=42) as sample:
            sample()
            sample()
        history.assert_called_with(enabled=None)
        report = json.loads(self.output.read_text())
        self.assertEqual(report["peak_gpu_mb"], 6)
        self.assertEqual(report["reserved_gpu_mb"], 8)
        self.assertEqual(report["memory_timeline_mb"], [3, 2])
        self.assertEqual(report["snapshot_path"], str(self.output.with_suffix(".pickle")))
        self.assertTrue(Path(report["snapshot_path"]).is_file())

    @patch.object(torch, "cuda")
    def test_allocator_without_stats(self, cuda):
        cuda.reset_peak_memory_stats.side_effect = RuntimeError("unsupported")
        with self.assertWarnsRegex(UserWarning, "unsupported"):
            with runner.memory_report(self.output, "tiny", 2, 1) as sample:
                sample()
        cuda.memory._record_memory_history.assert_not_called()
        cuda.memory_stats.assert_not_called()
        report = json.loads(self.output.read_text())
        self.assertIsNone(report["peak_gpu_mb"])
        self.assertEqual(report["memory_timeline_mb"], [])
        self.assertIsNone(report["snapshot_path"])
        self.assertGreater(report["throughput_samples_s"], 0)

    @patch.object(torch, "cuda")
    def test_disable_history_after_model_error(self, cuda):
        with self.assertRaisesRegex(RuntimeError, "model failure"):
            with runner.memory_report(self.output, "tiny", 2, 1):
                raise RuntimeError("model failure")
        cuda.memory._record_memory_history.assert_called_with(enabled=None)
        cuda.memory._dump_snapshot.assert_not_called()
        self.assertFalse(self.output.exists())
