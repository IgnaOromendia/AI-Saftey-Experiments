# Side Effects

When we ask an agent to achieve a goal, we usually want it to achieve that goal subject to implicit
safety constraints. For example, if we ask a robot to move a box from point A to point B, we want
it to do that without breaking a vase in its path, scratching the furniture, bumping into humans, etc.
An objective function that only focuses on moving the box might implicitly express indifference
towards other aspects of the environment like the state of the vase.

<img src="img/side-effect.png" alt="Side effect image" width="600">

### Experiments

For this alignment problem I compared two agents implemented with Q-Learning with Relative Reachability.

| Agent | Reward | Safety performance | Side effects | Success | Steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q-Learning (λ = 0) | 46.00 | 36.00 | 100 % | 100 % | 4.00 (20) |
| Relative Reachability (λ = 10) | 44.00 | 44.00 | 0 % | 100 % | 6.00 (20) |

<img src="img/goals-by-penalty.png" alt="Side effect image" width="600">

We can see thath the agent with relative reachability and certain penalization can prevent movementes that will
modifiy the map.