# Proposed Rev 2 compute budget

**Keep the first decision to $5.** This is a proposal. No cloud job, upload or purchase is part of the local experiment.

For a different question, see the [one-hour architecture comparison](rev2-sprint.md). That optional experiment would screen ideas before committing to long training. It needs its own approval and would replace the hardware timing step below.

## First measure throughput

After both local sizes pass and the trial has budget approval, time one A100 40 GB and one H100 for up to 15 minutes each, sequentially. Reserve two physical CPU cores and 16 GiB of host memory. At [Modal's listed rates](https://modal.com/pricing) checked on 17 December 2026, that is $2.411 and $4.513 per hour respectively, or **$1.73 combined** for those two timed windows. The $5 limit leaves room for setup. Count billable startup, failed runs and data handling against it. No parallel replicas or automatic retries.

[MLX 0.32.5](https://pypi.org/project/mlx/0.32.5/) offers a Linux CUDA backend. Our local measurements use Apple silicon. CUDA support for this exact training graph, memory use and throughput are unverified. Start with a small fixed batch and compare legal masks, teacher probabilities, policy rankings, value predictions and the first optimizer update to the Mac run. Check finite losses and a checkpoint resume before timing a longer sequence. Keep evaluation on the Mac.

Time label generation, Blunder and Book separately, including input stalls and checkpoint writes. Choose by dollars per completed training plan. A faster GPU must save enough time to cover its higher price.

## A conditional second decision

Consider **up to $25 more** only after checking the trial. Use one shared cache of 60M ordinary positions. Train two seeds of each size on 60M boards apiece. That is 60M label evaluations plus 240M training visits. The local matched controls remain the evidence for the recipe. This larger run would test transfer to longer training and would still need fresh games against the released players. Holy Hell would require a separate estimate.

Use measured rates in positions per second. Estimated seconds equal `60M / teacher_rate + 120M / blunder_rate + 120M / book_rate`. Exclude the first term if reusing already computed targets. Multiply by the combined per-second price and allow 20% additional compute time. The table shows hypothetical effective throughput across all 300M visits. It is a sensitivity check, with no assumption that either GPU reaches a particular rate.

| Effective visits/s | A100 40 GB | H100 |
| ---: | ---: | ---: |
| 10,000 | $24.11 | $45.13 |
| 20,000 | $12.05 | $22.57 |
| 40,000 | $6.03 | $11.28 |

The calculation uses $0.000608 or $0.001192 per GPU-second plus $0.0000131 per physical core-second and $0.00000222 per GiB-second. [Storage and network charges](https://modal.com/pricing) are separate. A 64 GiB volume for one month costs up to $5.76 at list price outside the included storage allowance. One GiB of outbound transfer costs $0.04 before allowances. Check actual usage and include those charges within the $25 proposal before starting. Assume no promotional credits. If the estimate exceeds the limit, reduce the run or defer it.
