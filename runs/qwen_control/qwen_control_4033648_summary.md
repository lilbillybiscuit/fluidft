# Qwen Control Benchmark Summary

Source: `jobs/logs/qwen_control_4033648.jsonl`

| run | framework | status | generations | metrics | final step | final loss | fault ranks | fault to next metric | exits |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `qwen-control-4033648-fluidft` | fluidft | completed | 1 | 8 | 7 | 0.4278 |  |  | {"0": 0, "1": 0, "2": 0, "3": 0} |
| `qwen-control-4033648-nvrx` | nvrx | completed | 2 | 8 | 7 | 0.4507 | 1 | 47.478s | {"0": 0, "1": 0, "2": 0, "3": 0} |
| `qwen-control-4033648-torchft` | torchft | incomplete | 1 | 0 | None |  | 1 |  | {"1": -9} |
