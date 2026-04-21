| Scenario | Description | NVRx (ckpt restart) | TorchFT (DP drop) | fluidft (planner) |
| --- | --- | :---: | :---: | :---: |
| `DP=4, single rank loss` | DP-only loss; cheap split | CkptRestart | DropUnit(dp) | DropUnit |
| `TP=4 div, single rank loss` | Shard divisibility holds; can shrink | CkptRestart | UNSUPPORTED | Shrink |
| `TP=4 indiv, single rank loss` | Shard not divisible; ckpt fallback | CkptRestart | UNSUPPORTED | FALLBACK |
| `PP=4, single rank loss` | Pipeline stage repartition | CkptRestart | UNSUPPORTED | Shrink |
| `DPx2 TPx4, single rank loss` | 2D mesh; cheap DP drop is preferred | CkptRestart | DropUnit(dp) | DropUnit |
