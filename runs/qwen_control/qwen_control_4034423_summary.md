# Qwen Control Benchmark Summary

Source: `jobs/logs/qwen_control_4034423.jsonl`

| run | framework | status | generations | metrics | evals | final step | loss delta | eval loss delta | eval acc delta | fault ranks | fault to next metric | exits |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `qwen-control-4034423-fluidft` | fluidft | completed | 1 | 31 | 4 | 31 | -2.7155 | -0.4713 | +0.0357 | 1 | 1.236s | {"0": 0, "1": -9} |
| `qwen-control-4034423-nvrx` | nvrx | completed | 2 | 32 | 4 | 31 | -3.0768 | -0.4619 | +0.0571 | 1 | 22.390s | {"0": 0, "1": 0} |
| `qwen-control-4034423-torchft` | torchft | incomplete | 1 | 0 | 0 | None |  |  |  | 1 |  | {"1": -9} |
