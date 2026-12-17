# Echo

Echo uses 469,142 parameters. It runs Compact’s four board blocks twice and gives each candidate two queries like Reply. A smaller value head leaves room for four learned scratch slots and a second read.

Imagine a move that leaves a rook exposed. One query might pick up the vulnerable square. Its summary then changes where the other query looks for an attacker. Both queries exchange information in parallel through the same 32 by 32 matrix. The four slots do the same from learned starting points shared across candidates. On the second read each candidate can retrieve those summaries alongside the 64 squares. Candidates never read each other, so padding and move order cannot supply clues.

The final queries and summaries adjust the direct move score. The third output contains the last two sets of square logits per move, excluding the four slot scores. The policy and value losses provide all supervision. The queries may learn other roles, and the square scores need not describe a legal reply. Echo never plays a move internally.

## Controls

With one checkpoint, compare the default against `use_slots=False` to remove shared scratch space while keeping the exchange. Then set `rounds=1` to remove the exchange and second read too. Calling the model with `refine=False` returns the direct policy while preserving the diagnostic logits. All controls leave the value prediction unchanged.

These switches measure reliance on each pathway at inference. To measure a benefit during learning, train matched controls from scratch. Repeated board blocks and a second read cost compute even when they reuse weights. Parameter count alone cannot predict speed or playing strength.

[Echo 2 experiments](../results/echo2.md) let each move's score depend on the other legal choices. The released players use the independent scores described above.

[Back to models](../README.md#models)
