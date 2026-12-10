= Reinforcement Learning (RL)
*Setting.* Agent alternates observations and actions $o_1, a_1, o_2, a_2, ...$; reward $r(s,a)$ (or cost $c$); maximize expected total (discounted) reward. Model: $P(s_1)$, $r(s,a)$, $T(s' | s,a)$; estimate $hat(T)(s'|s,a) = N(s,a,s')\/N(s,a)$. Markov: $P(o_(t+1) | "history") = P(o_(t+1) | o_t, a_t)$ $->$ $o$ is a *state*. \
*Types:* bandit / contextual bandit (1 step, context indep. of past), MDP (obs = state), POMDP (partial, e.g. one Atari frame), HMM (no actions), control (continuous). Time-dependence: put time index in state (finite horizon). \
*Why hard:* explore vs exploit; temporal credit assignment; rare mistakes matter; data depends on own policy (exposure bias). Choosing reward is hard (bugs!). \
*Return.* $G_t = r_t + gamma r_(t+1) + gamma^2 r_(t+2) + ... = r_t + gamma G_(t+1)$; $|V| <= r_max \/ (1-gamma)$. $gamma$ = prob. model stays valid ("egg today vs hen tomorrow"); makes sums converge, DP more stable. Too small $gamma$: *excessive impatience*. With costs + discount: far bad goal can look cheaper (treat as SSP instead). Settings: fixed horizon / stochastic shortest path (terminal state) / discounted. \
*Policy* $pi(a|s)$; for MDPs optimal policy can be deterministic & depend only on state.
$ V^pi (s) = sum_a pi(a|s) [r(s,a) + gamma sum_(s') T(s'|s,a) V^pi (s')] $
$ V^* (s) = max_a [r(s,a) + gamma sum_(s') T(s'|s,a) V^* (s')] $
$ Q^* (s,a) = r(s,a) + gamma sum_(s') T(s'|s,a) max_(a') Q^* (s',a') $
$Q^pi (s,a) = r + gamma sum_(s',a') T(s'|s,a) pi(a'|s') Q^pi (s',a')$; $V^pi (s) = sum_a pi(a|s) Q^pi (s,a)$; $V^* = max_a Q^*$. Advantage $A(s,a) = Q(s,a) - V(s)$. \
*Policy eval.* $V^pi$ = linear system in $|cal(S)|$ unknowns (lstsq) or DP: replace $=$ by $<-$ and iterate. *Value iteration*: same with $max_a$. *Q-iteration* similar. \
*Greedy policy* $pi'(s) = arg max_a [r + gamma sum T V]$ (needs model) $= arg max_a Q(s,a)$ (no model). Theorem: greedy w.r.t. $V^pi$ is at least as good as $pi$, strictly better unless optimal. *Policy iteration*: evaluate $<->$ greedy, monotone improvement. k-step lookahead also possible.
#table(
  columns: 2, inset: 1.5pt, stroke: 0.3pt,
  [*Method* (from samples)], [*Target* ($"new" = "old" + alpha("target" - "old")$)],
  [TD(0) for $V^pi$], [$r + gamma V(s')$],
  [SARSA ($Q^pi$, on-policy)], [$r + gamma Q(s', a')$, $a'$ actually taken; needs $(s,a,r,s',a')$],
  [Q-learning ($Q^*$, off-policy)], [$r + gamma max_(a') Q(s', a')$; any behavior data],
)
*Implementation:* compute targets with gradients *stopped* (frozen copy $V_"tgt"$, refresh every so often), loss $1/2 (V(s) - "target")^2$. Forgetting stop-grad = different algorithm. Base case: terminal $s'$ $->$ target $= r$ (still update!). *Terminated* $->$ future value 0; *truncated* (time limit / batch cutoff) $->$ bootstrap with $V(s')$ as usual. Minibatch interpolates sequential vs synchronous DP. \
*Function approx:* TD/SARSA reasonably safe; $max$ (Q-learning) risky, overestimates. \
*Exploration:* $epsilon$-greedy often not enough. *R-MAX*: unknown $(s,a)$ (too little data) treated as "utopia" (big reward, ends) $->$ plan greedily $->$ go collect data there, or it didn't matter. \
*Performance difference lemma:* $J(pi_1) - J(pi_2) = sum_(s,a) d^(pi_1)(s) pi_1(a|s) A^(pi_2)(s,a)$ ($d$ = discounted state visitation). \
*Policy gradient (REINFORCE).* $nabla_theta J = EE[sum_t A_t nabla_theta ln pi_theta (a_t | s_t)]$ (log-derivative trick $nabla p = p nabla ln p$); $A_t approx G_t - b(s_t)$. Loss $= -"mean"(A_t ln pi_theta (a_t|s_t))$ with $A_t$ treated as const. Baseline OK since $EE_(a ~ pi)[nabla ln pi(a|s)] = 0$ $->$ unbiased, lower variance. No model, no $T$ needed; on-policy. \
*Actor-critic:* learn critic $V$ or $Q$ (TD) to estimate $A$. *Reparam* (continuous $a = mu_theta (s) + z$): needs $partial Q \/ partial a$. Families: PPO $supset$ REINFORCE, SAC $supset$ actor-critic; RLOO / GRPO estimate advantage from several samples of the same prompt (mean of group as baseline).
