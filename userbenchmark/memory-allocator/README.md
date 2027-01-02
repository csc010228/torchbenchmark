# memory-allocator

使用不同的显存管理器运行模型，记录训练或推理各阶段的耗时（毫秒）。

## 内存采集

```bash
python run_benchmark.py memory-allocator -m resnet50 -o timing.json \
    --memory-consume-output results/memory.json
```

省略 `--memory-consume-output` 时不采集内存数据。指定后，预热结束才开始采集，
分析结果写入 `results/memory.json`，CUDA 快照写入 `results/memory.pickle`。
该参数可单独使用，无需指定 `-o`。

内存采集会在每轮迭代后同步 CUDA，可能影响耗时。若自定义分配器不支持显存统计，
则只记录 CPU 内存和性能指标，跳过显存统计和快照。

单进程和分布式入口都支持以下选项。

- `--no-snapshot` 只采集数值指标，不记录 CUDA 分配历史。
- `--max-snapshot-entries N` 限制快照中保留的历史事件数，默认 100000。

JSON 报告包含每轮平均耗时 `latency_ms`、每秒样本数 `throughput_samples_s`、
进程峰值 RSS 在测量期间的增量 `peak_cpu_mb`、显存分配和预留峰值
`peak_gpu_mb`、`reserved_gpu_mb`，以及每轮结束时已分配显存的序列
`memory_timeline_mb`。内存数值按 MiB 计算。CPU 模式或显存统计不可用时，
显存峰值为 `null`，序列为空。未生成快照时 `snapshot_path` 为 `null`。

分布式运行时每个全局 rank 单独写入 `memory.rank<N>.json` 和可选的
`memory.rank<N>.pickle`，报告中的吞吐量按当前 rank 计算。
详见[分布式运行示例](../distributed/README.md#per-gpu-memory-reports)。

## 显存池回调

单进程和分布式入口共用 [allocator_hooks.h](allocator_hooks.h)。将需要的函数实现
在分配器的同一个 `.so` 里，使用默认可见性的 C 符号。加载时会逐个检查导出符号，
可以只实现某个事件的开始或结束。没有导出任何回调时，不安装模块 hook 和
`TorchDispatchMode`，也不跟踪 Tensor。

例如，在现有分配器中加入以下代码，分配函数就可以按训练阶段选择内存池。
此例假设每个进程同一时间仅执行一个训练阶段。

```cpp
#include "allocator_hooks.h"
#include <atomic>

enum class Stage { idle, forward, backward, optimize };
static std::atomic<Stage> stage{Stage::idle};

extern "C" void tb_forward_begin()  { stage = Stage::forward; }
extern "C" void tb_backward_begin() { stage = Stage::backward; }
extern "C" void tb_optimize_begin() { stage = Stage::optimize; }
extern "C" void tb_forward_end()    { stage = Stage::idle; }
extern "C" void tb_backward_end()   { stage = Stage::idle; }
extern "C" void tb_optimize_end()   { stage = Stage::idle; }
```

```bash
python run_benchmark.py memory-allocator -m resnet50 -t train \
    -a /path/to/pool.so -mf pool_alloc -ff pool_free -o timing.json
```

推理用 `-t eval`。分布式运行时给
`torchbenchmark.util.distributed.memory-allocator-trainer.MemoryAllocatorTrainer`
同样传入 `-a`、`-mf` 和 `-ff`，每个 rank 独立加载。

### 事件与边界

- `tb_iteration_begin/end` 包围一次模型调用。参数为轮次、运行区间
  （`warmup`、`measure`、分布式可选的 `profile`）、`train` 或 `eval`、
  全局 rank（单进程为 0）。每个区间从第 0 轮开始。模型初始化和轮间采样在范围外。
- `tb_forward_begin/end`、`tb_backward_begin/end`、`tb_optimize_begin/end`
  对应实际执行的阶段。单进程训练仍要求模型支持分阶段训练。推理仅执行 forward，
  计时结果中未执行的阶段为 0。分布式入口执行训练。
- `tb_module_forward_begin/end` 对应当前线程上的 `nn.Module.__call__`。
  参数为模块对象 ID、从调用根开始的路径（例如 `ResNet.layer1.0.conv1`）和类名。
  共享模块的多次调用复用同一 ID。直接调用 `.forward()` 会绕过 PyTorch 模块 hook。
- `tb_module_backward_begin/end` 通过梯度 hook 标记输出和位置输入的首个梯度，
  避免 full backward hook 产生的视图影响原地操作。没有输出梯度时不触发。
  没有收到输入梯度时（如 Embedding 的整数输入），在 backward 阶段结束前补发 end。
  分支或共享 Tensor 上的反向事件可能交错，不能假设严格嵌套。
- `tb_operator_begin/end` 包围 PyTorch dispatcher 可见的算子调用，包括反向和
  优化器中的调用。名称包含重载，例如 `aten.add.Tensor`。融合算子内部、CUDA
  Graph 重放和底层 kernel 不一定逐个可见。算子异常退出也会调用 end。
- `tb_tensor_input/output` 在算子开始后、执行前报告每个 Tensor 输入，在执行后、
  算子结束前报告每个 Tensor 输出。包括嵌套参数、关键字参数和重复出现的 Tensor。
  `storage` 是存储基址，`data` 是首元素地址，`nbytes` 是逻辑字节数。
  视图可以共享存储。不可取的地址或形状为 NULL，未知字节数为 0。
- `tb_tensor_create` 在首次观察到算子输入或输出时触发，包括预先存在的参数和
  batch。进程内的跟踪 ID 跨轮次保持稳定。`tb_tensor_destroy` 用弱引用在 Python
  Tensor 对象回收时触发，可能晚于 iteration 结束，解释器退出时不强制补发。
  一个存储可以对应多个 Tensor，实际显存分配和释放以分配器的 malloc/free 为准。

所有回调均返回 `void`。字符串为 UTF-8，结构体、字符串和形状数组只在回调期间
有效。请按需复制元数据，勿直接解引用 GPU 地址或根据 Tensor 销毁事件释放显存。
回调可能在不同线程执行，需要自行同步共享状态，避免重入 PyTorch 或让 C++ 异常
跨过 C 接口。事件反映主机端调用顺序，不会等待 GPU 完成。逐算子和逐 Tensor
回调会增加运行开销，建议只导出需要的符号。

### 分布式通信

在 `tb_operator_begin` 和 `tb_operator_end` 之间，通过 `tb_tensor_input` 和
`tb_tensor_output` 查看通信缓冲区。以下是 PyTorch 2.11 中观察到的调用顺序。
算子名和参数顺序可能随 PyTorch 版本或后端变化。

| 算子 | Tensor 参数顺序 | 返回的 Tensor |
| --- | --- | --- |
| `c10d.allreduce_.default`、`c10d.broadcast_.default` | 原地更新的缓冲区 | 同一缓冲区 |
| `c10d._allgather_base_.default` | 完整参数缓冲区、本地分片 | 完整参数缓冲区 |
| `c10d._reduce_scatter_base_.default` | 本地梯度分片、待归约的梯度 | 本地梯度分片 |

FSDP 的 AllGather 和 ReduceScatter 都把目标缓冲区作为第一个参数传入，
因此它也会触发 `tb_tensor_input`。发送和接收 Tensor 可能共享 `storage`，
可以结合 `data`、`nbytes` 和形状判断各自使用的区域。
`tb_operator_end` 仅表示主机端调用返回。异步 NCCL 通信可能仍在使用缓冲区，
请勿据此提前释放或复用显存。
