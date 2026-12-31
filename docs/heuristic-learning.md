# Where learning happens

The [Heuristic Learning definition](https://trinkle23897.github.io/beating-neural-nets/) treats a policy edit in response to feedback as the learning step.
This distinction matters when the deployed program also updates numeric parameters.

## How deep can the fingers go?

On an impeller the fingers could reach only 6.1 mm down at the preferred contact pair.
They closed on air.
A different pair allowed 16.2 mm of travel and lifted the same object.
I added a depth term and tested six ways to weight it.
[See the 20-byte cost, the search and the paired results](../sim/GOLF.md).

## One score for both fingers

A grasp that maximized contact counts chose the blade of a pair of scissors.
After testing 20 formulas on 48 starts each, I paired each finger’s own distance and support and minimized the larger cost.
[See the measurements and the 24-byte score](../sim/ONE.md).

## From hardware rules to the original 14 KB simulation policy

The original hardware pipeline grew from 67,877 to 445,303 bytes of Python during development.
The difference was 377,426 bytes, or 8,008 additional lines including comments and whitespace.
The earlier baseline was measured locally and is outside this repository.

For the simulation experiment I optimized for what happened to the object.
I changed the rules after failed trials, reran the scenarios and counted first-try placements and final retention.
I let the policy choose different grasps and paths from the hardware implementation.

For example, long objects could catch on a pile during release.
An early rule changed the release after four deliveries, even when the bin was nearly empty.
The 14 KB policy [counts cells with high depth returns inside the bin](../sim/readable.py#L652).
It waits for [evidence from at least two scans](../sim/readable.py#L485) before adjusting the release of a long or tilted object.
The policy also [checks for displacement](../sim/readable.py#L307) before it closes on a target.
Run the [impact scene](../sim/README.md#change-the-scene) to see an incoming nut knock a target away.

After the rule changes, [source minification](../sim/build.py) reduced the complete simulation policy from 27,749 to 14,098 bytes.
The two size figures often quoted as 377 KB and 14 KB measure historical hardware code growth and a new simulation program, respectively.
The simulation program has no hardware drivers or online LinUCB state.
The two versions have different inputs and no claim of behavioral equivalence.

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
