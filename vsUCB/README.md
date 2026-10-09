- `main0.py`: Generates results for the simplified restaurant recommendation example (**Figure 1**).
- `IUCBvsUCB.py`: Generates the comparison between UCB and I-UCB (**Figure EC.2**).
- `IUCBvsUCB_quantile.py`: Generates the quantile-based comparison between UCB and I-UCB (**Figure EC.3**)

To view the figures, first run the scripts and wait for the outcomes to be automatically saved. Then enter the `plots` folder in the root directory and run `generate_figures`.

For Figure EC.2, the example examines UCB after it is adapted to incorporate behavioral constraints in the non-covariate setting. We consider $M=60$ agents and $N=6$ arms, each with a quota of 5. Each agent participates independently in each period with probability 0.8. The preference parameter $`g_{ji}^*`$ is independently drawn from $`U[0.2,1.2]`$. We set $`\gamma_0^*=0`$ and independently draw $`b_j(t)`$ from $`U[0,1]`$. The reward errors follow independent standard normal distributions. We set $T=150$ and $\alpha=0.01$, and report results from 40 independent simulation runs.

For Figure EC.3, we consider one agent and six arms, with mean rewards of 0.1, 0.1, 3.1, 3.1, 6.1, and 6.1, respectively. The errors are independently and identically sampled from a normal distribution with mean 0 and standard deviation 50. The initial trust is set to 10.1 and the trust decrement is 5. $`b(t)`$ is randomly sampled from $`U([0.1,3.1])`$.
