This is a benchmark for measuring PyTorch Distributed performance. 

An example run command. Results are outputted as a json file in --job_dir FOLDER.
```
python run_benchmark.py distributed --ngpus 8 --nodes 1  --model torchbenchmark.e2e_models.hf_bert.Model --trainer torchbenchmark.util.distributed.trainer.Trainer --distributed ddp --job_dir $PWD/.userbenchmark/distributed/e2e_hf_bert --profiler False
```
Supported options (not-exhaustive):
* `--model {torchbenchmark.e2e_models.hf_bert.Model, torchbenchmark.e2e_models.hf_t5.Model}`  
* `--distributed {ddp, fsdp, deepspeed, none}`
* `--profiler {True, False}`
  * If set to True, returns one trace for every GPU, saved into --job_dir FOLDER.
* multinode should work without issue (so `--nodes 2` or more)
* --ngpus is number of gpus per node

## Per-GPU memory reports

Pass `--memory-consume-output` to `MemoryAllocatorTrainer` to sample the timed
iterations after warmup. Omit it to disable collection. The same option works
with Slurm and with one `torchrun` process per GPU using `--scheduler local`.

For a two-node job, run this command on both hosts with `NODE_RANK` set to 0
or 1 and `MASTER_ADDR` set to the address of node 0. Install the selected
model's dependencies and make its data available on both hosts.

```bash
torchrun --nnodes=2 --nproc-per-node=2 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 \
  run_benchmark.py distributed --scheduler local --distributed ddp \
  --trainer torchbenchmark.util.distributed.memory-allocator-trainer.MemoryAllocatorTrainer \
  --model torchbenchmark.e2e_models.hf_bert.Model --batch-size 2 --iterations 3 \
  --job_dir results --memory-consume-output results/per_gpu/memory.json
```

Each global rank writes `memory.rank<N>.json` and `memory.rank<N>.pickle`.
The JSON identifies the host, local rank and GPU UUID and includes per-rank
throughput, latency, CPU RSS growth, peak allocated and reserved GPU memory,
and the allocated memory after each step. Mount the output directory when
using disposable containers. Use a separate directory for each run.

Collection synchronizes CUDA after each step and can affect timings. Snapshots
cover allocations tracked by PyTorch. If the pluggable allocator lacks memory
statistics, the report retains CPU and timing metrics and skips the snapshot.
