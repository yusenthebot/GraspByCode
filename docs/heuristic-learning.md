# Where learning happens

The [Heuristic Learning definition](https://trinkle23897.github.io/beating-neural-nets/) treats a policy edit in response to feedback as the learning step.
This distinction matters when the deployed program also updates numeric parameters.

## A policy edit that changes a decision

A very thin card can be labelled “paper”.
In an earlier revision, that label routed the card to a soft-object pinch.
A subsequent edit made an exception for items at most 6 mm high whose narrow side fits the gripper.
See [generate_grasp_candidates](../pipeline/grasp_strategies.py#L958).

We compared the two historical versions of that function on identical synthetic inputs.
The generator changed by one conditional between these revisions.
The fixture uses 800 points, seed 42, a 76 × 38 mm footprint and 29.4 degrees of yaw.
Each cell reports the **first proposed strategy** before IK and ranking.

| Height and label | Before the edit | After the edit | Released snapshot |
| --- | --- | --- | --- |
| 4 mm, paper | ridge_edge_pinch_peak | flat_antipodal | flat_antipodal |
| 4 mm, card | flat_antipodal | flat_antipodal | flat_antipodal |
| 10 mm, paper | ridge_edge_pinch_peak | ridge_edge_pinch_peak | ridge_edge_pinch_peak |
| 10 mm, card | flat_antipodal | flat_antipodal | flat_antipodal |

The [regression test](../tests/test_release.py) reproduces the final column.
The old revisions are outside this distribution.
The change makes the thin-card decision less sensitive to the label while retaining label dependence on thicker items.
It measures a change in proposals, without measuring physical grasp success.

The author describes using Gemini 4 Neon during hardware development.
If the coding agent or operator inspected physical outcomes, revised these rules and tested again, that development loop fits heuristic learning.
Source changes and engineering notes support iterative refinement.
The snapshot contains neither the full agent transcript nor a trace linking each trial to a specific patch.

## Within a run

1. [Grasp rules](../pipeline/grasp_strategies.py#L958) propose a finite set of poses from label families, local width, relief, shape and jaw limits.
2. [The planner](../pipeline/planner.py#L645) checks kinematics and clearance, then scores feasible poses using a 16-feature discounted LinUCB model plus a descent penalty.
   The historical docstring still says 14 dimensions.
   The actual feature list and computed vector have 16 entries.
3. [The executor](../pipeline/executor.py#L178) passes success, width change, holding torque and attempt count to the reward function.
   [The bandit](../pipeline/grasp_learner.py#L282) updates a matrix and vector and stores state locally.
   A later failed visual verification [adds a zero-reward observation](../pipeline/executor.py#L1352) without removing the earlier result.
   A rolling update statistic need not equal success per physical pick.
4. Failed strategies can be avoided near the same location during the episode.
   [The post-run tool](../scripts/tune_after_run.py#L78) proposes bounded perception threshold changes and writes them only with `--apply`.

In a local run of `python -m scripts.offline_demo`, the planner selected a rotated variant of the first proposal.
The same pose's predicted score fell from 1.73958 to 0.56547 after one synthetic failure and a reload.
The temporary state was discarded.
No source code changed during that update.

## What would establish generalization?

Freeze the program before evaluating new object families, layouts and camera placements.
Compare the earlier program, the edited program with a frozen scorer, and the same edited program with online updates under matched trial budgets.
Reset the posterior between independent runs.
Record first-attempt success, verified placements, retries and time per item.
Report the held-out split separately from the development objects.
The demo and regression suite establish neither that comparison nor an advantage over AnyGrasp.
