| strategy | recovery_ms (med) | min | max | steps_lost | loss_after | world_after | rebuilt_opt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nvrx_ckpt_restart` | 961.9 | 960.3 | 997.1 | 3 | 0.5654 | 7 | True |
| `torchft_drop` | 65.0 | 64.9 | 65.5 | 0 | 0.4577 | 7 | False |
| `fluidft_planned` | 72.0 | 71.9 | 72.4 | 0 | 0.4577 | 7 | False |

### Per-stage breakdown (ms, median)

| strategy | quiesce | split_group | pg re-init | ckpt load | DTensor redist | MigrateOpt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nvrx_ckpt_restart` | 0.25 | 0.00 | 642.18 | 13.53 | 0.00 | 0.00 |
| `torchft_drop` | 0.42 | 64.59 | 0.00 | 0.00 | 0.00 | 0.00 |
| `fluidft_planned` | 0.44 | 70.78 | 0.00 | 0.00 | 0.00 | 0.00 |
