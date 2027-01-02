"""Optional C callbacks shared by the TorchBench pluggable allocator runners."""

import ctypes as ct
import weakref
from contextlib import contextmanager, ExitStack
from itertools import count
from pathlib import Path
from threading import get_ident

import torch
from torch.nn.modules import module as nn_module
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.weak import WeakTensorKeyDictionary


class _TensorInfo(ct.Structure):
    # Keep in sync with userbenchmark/memory-allocator/allocator_hooks.h.
    _fields_ = [
        ("id", ct.c_uint64),
        ("storage", ct.c_void_p),
        ("data", ct.c_void_p),
        ("nbytes", ct.c_uint64),
        ("device", ct.c_char_p),
        ("dtype", ct.c_char_p),
        ("ndim", ct.c_uint64),
        ("shape", ct.POINTER(ct.c_int64)),
    ]


_ITERATION = (ct.c_uint64, ct.c_char_p, ct.c_char_p, ct.c_int64)
_MODULE = (ct.c_uint64, ct.c_char_p, ct.c_char_p)
_SIGNATURES = {
    f"{event}_{edge}": args
    for event, args in {
        "iteration": _ITERATION,
        "forward": (),
        "backward": (),
        "optimize": (),
        "module_forward": _MODULE,
        "module_backward": _MODULE,
        "operator": (ct.c_char_p,),
    }.items()
    for edge in ("begin", "end")
}
_SIGNATURES.update(
    tensor_create=(ct.POINTER(_TensorInfo),),
    tensor_destroy=(ct.c_uint64,),
    tensor_input=(ct.POINTER(_TensorInfo),),
    tensor_output=(ct.POINTER(_TensorInfo),),
)


def install_allocator(path, malloc_func, free_func):
    """Install before CUDA initialization. An ordinary allocator needs no hooks."""
    if not path:
        return None
    # Path("./pool.so") loses the "./" required by dlopen for local files.
    path = str(Path(path).resolve()) if Path(path).is_file() else str(path)
    allocator = torch.cuda.memory.CUDAPluggableAllocator(path, malloc_func, free_func)
    torch.cuda.memory.change_current_allocator(allocator)
    library = ct.CDLL(path)
    callbacks = {}
    for name, args in _SIGNATURES.items():
        callback = getattr(library, "tb_" + name, None)
        if callback is not None:
            callback.argtypes = args
            callback.restype = None
            callbacks[name] = callback
    return AllocatorHooks(callbacks) if callbacks else None


_tensor_ids = count(1)


def _tensor_info(tensor, tensor_id):
    # Some tensors (e.g. sparse tensors) have no directly addressable storage.
    storage = data = None
    if (
        tensor.layout == torch.strided
        and not tensor.is_meta
        and not tensor.is_nested
        and not hasattr(tensor, "fake_mode")
    ):
        try:
            storage = tensor.untyped_storage().data_ptr()
            data = tensor.data_ptr()
        except RuntimeError:
            pass
    shape = None
    if not tensor.is_nested and all(isinstance(d, int) for d in tensor.shape):
        shape = (ct.c_int64 * tensor.ndim)(*tensor.shape)
    numel = tensor.numel()
    return _TensorInfo(
        tensor_id,
        storage,
        data,
        numel * tensor.element_size() if isinstance(numel, int) else 0,
        str(tensor.device).encode(),
        str(tensor.dtype).encode(),
        tensor.ndim,
        shape,
    )


class _OperatorMode(TorchDispatchMode):
    def __init__(self, callbacks):
        super().__init__()
        self.begin = callbacks.get("operator_begin")
        self.end = callbacks.get("operator_end")
        self.create = callbacks.get("tensor_create")
        self.destroy = callbacks.get("tensor_destroy")
        self.input = callbacks.get("tensor_input")
        self.output = callbacks.get("tensor_output")
        self.observe_inputs = self.create or self.destroy or self.input
        self.observe_outputs = self.create or self.destroy or self.output
        if self.observe_inputs or self.observe_outputs:
            self.ids = WeakTensorKeyDictionary()

    def _observe(self, values, callback):
        for tensor in tree_leaves(values):
            if not isinstance(tensor, torch.Tensor):
                continue
            tensor_id = self.ids.get(tensor)
            first = tensor_id is None
            if first:
                tensor_id = next(_tensor_ids)
                self.ids[tensor] = tensor_id
                if self.destroy:
                    # Never capture the Tensor or synthesize frees at interpreter exit.
                    weakref.finalize(tensor, self.destroy, tensor_id).atexit = False
            if callback or (first and self.create):
                info = _tensor_info(tensor, tensor_id)
                if first and self.create:
                    self.create(ct.byref(info))
                if callback:
                    callback(ct.byref(info))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func).encode() if self.begin or self.end else None
        if self.begin:
            self.begin(name)
        try:
            if self.observe_inputs:
                self._observe((args, kwargs), self.input)
            result = func(*args, **kwargs)
            if self.observe_outputs:
                self._observe(result, self.output)
            return result
        finally:
            if self.end:
                self.end(name)


class _ModuleHooks:
    """Use gradient boundaries like ModuleTracker, without introducing views.

    Full backward hooks wrap module inputs and outputs in views, which breaks
    common in-place operations such as the ones in torchvision ResNets.
    """

    def __init__(self, callbacks, stack):
        self.stack = stack
        self.thread = get_ident()
        self.forward_begin = callbacks.get("module_forward_begin")
        self.forward_end = callbacks.get("module_forward_end")
        self.backward_begin = callbacks.get("module_backward_begin")
        self.backward_end = callbacks.get("module_backward_end")
        self.names = {}
        self.calls = []
        self.active = {}

        # Learn the root's module names before any child returns, even if only
        # an end callback is exported. Global hooks also see dynamic modules.
        stack.callback(nn_module.register_module_forward_pre_hook(self._pre).remove)
        if self.forward_end or self.backward_begin or self.backward_end:
            handle = nn_module.register_module_forward_hook(self._post, always_call=True)
            stack.callback(handle.remove)

    def _grad_hook(self, values, hook):
        tensors = [
            t
            for t in tree_leaves(values)
            if isinstance(t, torch.Tensor) and t.requires_grad
        ]
        if not tensors:
            return
        # "all" retains intermediate gradients and can fail for leaf tensors
        # passed to autograd.grad(). Mark the first gradient at each boundary.
        handle = torch.autograd.graph.register_multi_grad_hook(tensors, hook, mode="any")
        self.stack.callback(handle.remove)

    def _pre(self, module, inputs):
        if get_ident() != self.thread:
            return
        if id(module) not in self.names:
            for name, child in module.named_modules(prefix=type(module).__name__):
                self.names.setdefault(id(child), name.encode())
        info = id(module), self.names[id(module)], type(module).__name__.encode()
        if self.forward_begin:
            self.forward_begin(*info)
        if self.forward_end or self.backward_begin or self.backward_end:
            call = object()
            self.calls.append((call, info))
            if self.backward_end and torch.is_grad_enabled():
                self._grad_hook(inputs, lambda grad: self._finish(call))

    def _post(self, module, inputs, output):
        if get_ident() != self.thread:
            return
        call, info = self.calls.pop()
        if self.forward_end:
            self.forward_end(*info)
        if not (self.backward_begin or self.backward_end) or not torch.is_grad_enabled():
            return

        def begin(grad):
            if self.backward_end:
                self._finish(call)
                self.active[call] = info
            if self.backward_begin:
                self.backward_begin(*info)

        self._grad_hook(output, begin)

    def _finish(self, call):
        info = self.active.pop(call, None)
        if info is not None:
            self.backward_end(*info)

    def finish_backward(self):
        # No input gradient arrives for e.g. the first layer or token embeddings.
        while self.active:
            _, info = self.active.popitem()
            self.backward_end(*info)


class AllocatorHooks:
    def __init__(self, callbacks):
        self.callbacks = callbacks
        self.modules = None
        self.track_modules = any(k.startswith("module_") for k in callbacks)
        self.dispatch = None
        if any(k.startswith(("operator_", "tensor_")) for k in callbacks):
            self.dispatch = _OperatorMode(callbacks)

    @contextmanager
    def iteration(self, index, phase, test, rank=0):
        args = (index, phase.encode(), test.encode(), rank)
        with ExitStack() as stack:
            if self.track_modules:
                self.modules = _ModuleHooks(self.callbacks, stack)
            if self.dispatch is not None:
                stack.enter_context(self.dispatch)
            with self.stage("iteration", *args):
                try:
                    yield
                finally:
                    if self.modules:
                        self.modules.finish_backward()
                        self.modules = None

    @contextmanager
    def stage(self, name, *args):
        begin = self.callbacks.get(name + "_begin")
        end = self.callbacks.get(name + "_end")
        if begin:
            begin(*args)
        try:
            yield
        finally:
            if name == "backward" and self.modules:
                self.modules.finish_backward()
            if end:
                end(*args)
