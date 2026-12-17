# How could a tiny chess player teach itself?

Pick a board where two players disagree. Choose a move before looking at the engine’s answer. The [training guide](training.md) explains the targets. These five questions connect the research to experiments we ran.

## 1. What would you do with twice the computing time?

Read the chess and Go examples in Rich Sutton’s [The Bitter Lesson](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf). Sutton argues that search and learning tend to win over time because they can keep using more computation. A hand-written rule like “prefer checks” gives the same advice forever.

In [V4](../../benchmarks/results/v4.md), the 906,363-weight player matched a top engine move on 39.83% of 32,768 test boards halfway through its million-position pass. At the end it reached 42.74%, averaging three runs.

## 2. What does the runner-up tell you?

[Knowledge distillation](https://arxiv.org/pdf/1503.02531#page=2) lets a student learn from a teacher’s probabilities. Imagine two players choosing among three moves. One gives them 51%, 48% and 1%. The other gives them 98%, 1% and 1%. Both pick the same move.

**Try it.** Average those numbers by hand. The second move gets 24.5%, well ahead of the third. The full set of probabilities is called a *soft label*. Even a confident teacher can miss a fork.

## 3. Can siblings teach each other?

Three copies of one pretrained player see the same engine labels in different orders. In the separate peer experiment, each learns solely from its two siblings’ soft labels. In [Deep Mutual Learning](https://arxiv.org/pdf/1706.00384#page=2), the students also keep learning from the original labels throughout training.

On the same V4 test, the peer correction fixed 742 picks per seed and spoiled 761 on average. All three players can agree on a blunder.

## 4. What should a player remember?

Look at Figure 1 in [MuZero](https://arxiv.org/pdf/1911.08265#page=3). It learns an internal summary that helps predict moves, rewards and outcomes. Our separate module updates a summary twice per candidate move using tactical labels. Two updates alone don’t establish that it can see two moves ahead.

The [peer prediction proposal](peer-future.md) asks what a player could learn from the position after an opponent’s reply.

## 5. Where could fresh feedback come from?

[AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) learns move preferences from search and estimates who will win from self-play results.

In the [outcome trials](../results/outcome-pilot.md), Echo learned from final results against three opponents. Try playing your position several times while swapping sides. Can you spot a game where a late mistake made a good first move look bad?

[Back to training](../README.md#training)
