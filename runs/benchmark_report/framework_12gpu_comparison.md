# 12-GPU FluidFT vs TorchFT Comparison

| run | framework | status | metric steps | ready events | completed ranks | fault time s | first apply ms | all apply ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FluidFT r1 | fluidft | completed | 80 | 12 | 11 | 26.0 | 885.4 | 3602.5 |
| FluidFT r9 | fluidft | completed | 80 | 12 | 11 | 24.4 | 876.6 | 3403.7 |
| TorchFT r1 | torchft | failed/no metrics | 0 | 26 | 0 | 37.8 |  |  |
| TorchFT r9 | torchft | failed/no metrics | 0 | 20 | 0 | 39.5 |  |  |

TorchFT emitted no metric_step events in the two comparable 12-GPU fault attempts. Its logs show repeated restarts followed by ManagerClient transport errors, so these are failure-mode data points rather than throughput curves.
