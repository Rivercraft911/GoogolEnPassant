# How could a tiny chess player teach itself?

Start with one position where the three players disagree. Pick your move before you look at the engine’s answer. Keep that board handy as you read. The [training guide](training.md) covers how the players learn today. The experiments below are ideas to try next.

## 1. What would you do with twice the computing time?

Read the chess and Go examples in Rich Sutton’s [The Bitter Lesson](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf). Sutton argues that search and learning tend to win over time because they can keep using more computation. A hand-written rule like “prefer checks” gives the same advice forever.

**Try it.** Score the base player on the same unseen positions halfway through training and at the end. How often does it pick the engine’s move? Check all three runs. A tiny model might run out of useful examples early.

## 2. What does the runner-up tell you?

[Knowledge distillation](https://arxiv.org/pdf/1503.02531#page=2) lets a student learn from a teacher’s probabilities. Imagine two players choosing among three moves. One gives them 51%, 48% and 1%. The other gives them 98%, 1% and 1%. Both pick the same move.

**Try it.** Average those numbers by hand. The second move gets 24.5%, well ahead of the third. The full set of probabilities is called a *soft label*. Even a confident teacher can miss a fork.

## 3. Can siblings teach each other?

Three copies of one pretrained player see the same engine labels in different orders. In the separate peer experiment, each learns solely from its two siblings’ soft labels. In [Deep Mutual Learning](https://arxiv.org/pdf/1706.00384#page=2), the students also keep learning from the original labels throughout training.

**Try it.** On unseen positions, count how often peer training fixes a wrong pick and how often it spoils a correct one. All three siblings can agree on a blunder.

## 4. What should a player remember?

Look at Figure 1 in [MuZero](https://arxiv.org/pdf/1911.08265#page=3). It learns an internal summary that helps predict moves, rewards and outcomes. Our separate module updates a summary twice per candidate move using tactical labels. Two updates alone don’t establish that it can see two moves ahead.

**Try it.** For moves played in recorded games, try teaching the module to predict the opponent’s reply. This gives us a target without writing a rule for every tactic. Check move quality on unseen games, since players sometimes miss the best reply.

## 5. Where could fresh feedback come from?

[AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) learns move preferences from search and estimates who will win from self-play results.

**Try it.** Play out your original position several times with the siblings, swapping sides. Record the first move and final result. Can you spot a game where a later mistake made a good first move look bad?

[Back to training](../README.md#training)
