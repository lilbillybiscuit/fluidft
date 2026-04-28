# Qwen Control Benchmark Summary

Source: `jobs/logs/qwen_control_4037795.jsonl`

| run | framework | status | generations | metrics | evals | final step | loss delta | eval loss delta | eval acc delta | plan ms | fault to next metric | commit to next metric | exits |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen-midtrain-4037775rerun-fluidft` | fluidft | incomplete | 1 | 11 | 1 | 10 | -2.1751 | +0.0000 | +0.0000 |  |  |  | {"1": -9, "2": -6} |
| `qwen-midtrain-4037775rerun-nvrx` | nvrx | completed | 2 | 24 | 3 | 23 | -2.1296 | -0.0399 | +0.0278 |  | 38.638s |  | {"0": 0, "1": 0, "2": 0, "3": 0} |
| `qwen-midtrain-4037775rerun-torchft` | torchft | incomplete | 1 | 0 | 0 | None |  |  |  |  |  |  | {"1": -9} |
