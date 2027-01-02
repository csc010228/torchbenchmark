# memory-allocator

使用不同的显存管理器运行模型，记录训练各阶段的耗时。

```bash
python run_benchmark.py memory-allocator -m resnet50 -o timing.json \
    --memory-consume-output results/memory.json
```

省略 `--memory-consume-output` 时不采集内存数据。指定后，预热结束才开始采集，
分析结果写入 `results/memory.json`，CUDA 快照写入 `results/memory.pickle`。
该参数可单独使用，无需指定 `-o`。

内存采集会在每轮迭代后同步 CUDA，可能影响耗时。若自定义分配器不支持显存统计，
则只记录 CPU 内存和性能指标，跳过显存统计和快照。
