# Rev 2 compute budget

**The first campaign spent $36.20 of $40 before credits.** The [two independent tests](../results/rev2-confirmation.md) passed. The [metered report](../results/rev2-cuda.md#what-the-full-gpu-experiments-cost) includes the hardware trials, teacher pilot, student fits, stopped attempts and unassigned project entries. The remaining $3.80 would cover less than one 30M Book run at the slower observed rate.

## Proposed next reservation

Prepare labels and test the input reader locally. For the first paid comparison, give Book 30M new positions in one fit and three visits to 10M positions in another. Keep the network, initialization, updates and decay schedule identical. Repeat the pair with a new seed if that result would affect the data choice. Run all game evaluations on the Mac. The [data plan](rev2-scaling.md) describes the files and checkpoints.

**The proposed cap for the first pair is $15**, including input tests and startup. Check the actual meter before a second pair. This proposal requires a new budget. The figures below use the earlier B200 reservation estimate of $7.73 per hour including CPU and memory. They assume one GPU and sequential Book fits. They exclude new uploads, storage, off-GPU processing, egress and changes to the price.

| Book experiment | Visits computed | GPU time | Compute estimate |
| --- | ---: | ---: | ---: |
| One 30M fit | 30M | 25–39 min | $3.27–5.06 |
| 30M fresh and 3 × 10M, share the first 10M | 50M | 42–65 min | $5.45–8.43 |
| Same pair with independent starts | 60M | 51–79 min | $6.54–10.12 |
| Two seeds, shared start within each pair | 100M | 85–131 min | $10.91–16.86 |
| Two seeds, four separate fits | 120M | 102–157 min | $13.09–20.23 |
| One full pass at 180M | 180M | 152–236 min | $19.63–30.35 |
| Three full passes at 180M | 540M | 457–707 min | $58.89–91.04 |

Divide visits by the [measured rates](../../benchmarks/results/v63-usage.json) of 19,688.58 and 12,736.41 completed visits per reservation second. Multiply hours by the planning rate. These are two observed scenarios. The smaller data files, transfer speed and longer schedules could change throughput. Test the first two blocks including validation and restart before using a longer reservation. Stop if projected total charges would exceed the new cap.

Each player follows a 30M schedule. Both arms use the same first 10M inputs in the same order. Computing those updates once and copying the weights, optimizer moments and counters leaves 20M visits for each continuation. That saves one sixth of the updates. The savings depend on [restoring the checkpoint](rev2-scaling.md#check-the-optimizer-before-a-long-run) correctly on the rented GPU. Keep the 60M row for planning until this is verified. File transfer, validation and checkpoint time could differ from the earlier campaign. Include those charges in the cap.

The 30M comparison uses the filtered scale pool and [new match starts](../datasets/rev2-scale-openings.md). A separate 30M comparison with [V1 Book](rev2-release-budget.md) requires its original board order and a different fit. The table does not combine them. A 180M run would need a separate decision after the smaller experiments.

## Earlier proposal before measuring the hardware

The original proposal below used hypothetical speeds. The [actual GPU trials](../results/rev2-cuda.md) supersede it.

For a different question, see the [one-hour architecture comparison](rev2-sprint.md). That optional experiment would screen ideas before committing to long training. It needs its own approval and would replace the hardware timing step below.

### First measure throughput

After both local sizes pass and the trial has budget approval, time one A100 40 GB and one H100 for up to 15 minutes each, sequentially. Reserve two physical CPU cores and 16 GiB of host memory. At [Modal's listed rates](https://modal.com/pricing) checked on 17 December 2026, that is $2.411 and $4.513 per hour respectively, or **$1.73 combined** for those two timed windows. The $5 limit leaves room for setup. Count billable startup, failed runs and data handling against it. No parallel replicas or automatic retries.

[MLX 0.32.5](https://pypi.org/project/mlx/0.32.5/) offers a Linux CUDA backend. Our local measurements use Apple silicon. CUDA support for this exact training graph, memory use and throughput are unverified. Start with a small fixed batch and compare legal masks, teacher probabilities, policy rankings, value predictions and the first optimizer update to the Mac run. Check finite losses and a checkpoint resume before timing a longer sequence. Keep evaluation on the Mac.

Time label generation, Blunder and Book separately, including input stalls and checkpoint writes. Choose by dollars per completed training plan. A faster GPU must save enough time to cover its higher price.

### A conditional second decision

Consider **up to $25 more** only after checking the trial. Use one shared cache of 60M ordinary positions. Train two seeds of each size on 60M boards apiece. That is 60M label evaluations plus 240M training visits. The local matched controls remain the evidence for the recipe. This larger run would test transfer to longer training and would still need fresh games against the released players. Holy Hell would require a separate estimate.

Use measured rates in positions per second. Estimated seconds equal `60M / teacher_rate + 120M / blunder_rate + 120M / book_rate`. Exclude the first term if reusing already computed targets. Multiply by the combined per-second price and allow 20% additional compute time. The table shows hypothetical effective throughput across all 300M visits. It is a sensitivity check, with no assumption that either GPU reaches a particular rate.

| Effective visits/s | A100 40 GB | H100 |
| ---: | ---: | ---: |
| 10,000 | $24.11 | $45.13 |
| 20,000 | $12.05 | $22.57 |
| 40,000 | $6.03 | $11.28 |

The calculation uses $0.000608 or $0.001192 per GPU-second plus $0.0000131 per physical core-second and $0.00000222 per GiB-second. [Storage and network charges](https://modal.com/pricing) are separate. A 64 GiB volume for one month costs up to $5.76 at list price outside the included storage allowance. One GiB of outbound transfer costs $0.04 before allowances. Check actual usage and include those charges within the $25 proposal before starting. Assume no promotional credits. If the estimate exceeds the limit, reduce the run or defer it.
