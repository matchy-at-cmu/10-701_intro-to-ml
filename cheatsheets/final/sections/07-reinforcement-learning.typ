= Reinforcement Learning (RL)
*Notation*: $s$=state, $a$=action, $r(s,a)$=reward, $T(s'|s,a)$=transition prob, $gamma in [0,1)$=discount, $alpha in (0,1]$=learning rate (step size), $pi(a|s)$=policy, $G_t = sum_(i>=t) gamma^(i-t) r_i = r_t + gamma G_(t+1)$=return, $V^pi (s)=EE[G_t|s_t=s, pi]$, $Q^pi (s,a)$=take $a$ then follow $pi$, $A^pi (s,a)=Q^pi (s,a)-V^pi (s)$=advantage, $d^pi (s)$=discounted state visitation.\
*Model & Markov*: $P(s_1), r(s,a), T(s'|s,a)$; count MLE $hat(T)(s'|s,a)=N(s,a,s')\/N(s,a)$ (若某些 $(s,a)$ 结束到 goal, 行和 $<1$, 称 *substochastic*). Markov: $P(o_(t+1)|"history")=P(o_(t+1)|o_t,a_t) arrow o$ 是 state. *Types*: contextual bandit (horizon 1), MDP (obs=state), POMDP (partial obs, 单帧 Atari), HMM (无 action), control (连续); non-stationary (deadline): 把时间放进 state. *Why hard*: explore-exploit, temporal credit assignment, exposure bias, reward bugs.\
*Discount & Horizon*: 每步常数 $r$ 无限步: $V = r + gamma r + gamma^2 r + dots = r\/(1-gamma)$ (或 Bellman $V=r+gamma V$). 每步以 $1-gamma$ 结束 ($gamma$ 继续): 第 $t$ 步存活 prob $= gamma^(t-1)$, expected horizon $= sum_(t>=1) gamma^(t-1) = 1\/(1-gamma)$. $|V|<=r_max\/(1-gamma)$; too small $gamma$ = excessive impatience; w/ costs + discount, distant bad outcomes look cheap (use SSP instead).
== Bellman Equations & Derivations
*Deriving Bellman Eq from $V^pi$*: *(1)* Split 1st step: $G_t = r_t + gamma G_(t+1)$. *(2)* Law of total prob on $a$: $V^pi (s) = sum_a pi(a|s) EE[r_t + gamma G_(t+1) | s, a]$. *(3)* $EE[r_t|s,a]=r(s,a)$; Markov property (future from $s'$ depends only on $s'$): $EE[G_(t+1)|s,a] = sum_(s') T(s'|s,a) V^pi (s')$. *(4)* Combine ($V^pi (s)=sum_a pi(a|s)Q^pi (s,a)$, $V^*=max_a Q^*$):
$ V^pi (s) = sum_a pi(a|s) [r(s,a) + gamma sum_(s') T(s'|s,a) V^pi (s')] $
$ V^*(s) = max_a [r(s,a) + gamma sum_(s') T(s'|s,a) V^*(s')] $
$ Q^*(s,a) = r(s,a) + gamma sum_(s') T(s'|s,a) max_(a') Q^*(s',a') $
*Policy eval*: $r_pi (s)=sum_a pi(a|s)r(s,a)$, $T_pi (s,s')=sum_a pi(a|s)T(s'|s,a)$ $arrow V = r_pi + gamma T_pi V$:
$ V^pi = (I - gamma T_pi)^(-1) r_pi $
(DP 迭代 $V <- r_pi + gamma T_pi V$; VI 用 $max_a$). *Greedy & Policy iteration*: $pi'(s) = arg max_a [r + gamma sum T V]$ (needs model) $= arg max_a Q(s,a)$ (model-free); greedy gives $A^pi >= 0$, PDL guarantees monotone improvement.\
*Hand-calc $V^*, Q^*, A^*$ & VI*: work backwards from $V("goal")=0$; self-loop $V=r+gamma V arrow V=r\/(1-gamma)$ ($r=3, gamma=1\/2 arrow V(B)=6$); *Value Iteration*: start $V_0(s)=0$, iterate $V_(k+1)(s)=max_a [r(s,a)+gamma sum_(s') T(s'|s,a) V_k (s')]$; *Policy eval*: solve linear eqs $V(s)=sum_a pi[r+gamma sum T V(s')]$; compute $Q^*(s,a)=r+gamma V^*(s')$ & check $V^*=max_a Q^*$; optimal iff $A^*=Q^*-V^*<=0$ for all $a$.
== TD, SARSA, Q-learning & Overestimation
*Unified update* ($alpha in (0,1]$ = *learning rate / step size*; replace Bellman expectation w/ observed $r, s'$):
$ "new" = "old" + alpha ("target" - "old") $
#table(
 columns: (0.85fr, 1.55fr), inset: (x: 1pt, y: 0.7pt), stroke: 0.4pt + gray,
 [*Method*], [*Target & Properties*],
 [TD(0) ($V^pi$)], [$r + gamma V(s')$ (data from $pi$)],
 [SARSA ($Q^pi$, on-policy)], [$r + gamma Q(s', a')$, $a'$ = actual next action; needs $(s,a,r,s',a')$],
 [Q-learning ($Q^*$, off-policy)], [$r + gamma max_(a') Q(s', a')$; any behavior data (w/ enough exploration)],
)
*Worked comparison*: old $Q(s,a)=2, r=1, Q(s',dot)={4,0}$, actual $a'$ picked $0$, $gamma=alpha=1\/2$: SARSA target $=1+0.5 dot 0=1 arrow 1.5$; Q-learning target $=1+0.5 dot 4=3 arrow 2.5$. *Implementation*: target uses *stop-gradient* (frozen $V_"tgt"$, loss $1\/2 (V(s)-"target")^2$). *Terminated* (goal): target $= r$ (still update); *Truncated* (time limit): still bootstrap, target $= r + gamma V(s')$ (unless time is in state).\
*Proof: Q-learning Overestimation*: *(1)* 设 $hat(Q)(s',a) = Q(s',a) +$ zero-mean noise, 即 $EE[hat(Q)(s',a)] = Q(s',a)$. *(2)* $max$ 是 convex function, 由 *Jensen's inequality*: $EE[max_a hat(Q)(s',a)] >= max_a EE[hat(Q)(s',a)] = max_a Q(s',a)$. *(3)* Intuition: taking $max$ over noisy estimates picks whichever happened to overestimate, and bootstrapping amplifies it (TD/SARSA have no $max$). *Exploration*: $epsilon$-greedy probability of reaching distant states decays exponentially; *R-MAX* treats rare $(s,a)$ as max-reward utopia so greedy planning explores actively (optimism in the face of uncertainty).
== Policy Gradient Proofs
*Performance Difference Lemma (PDL)*:
$ J(pi_1) - J(pi_2) = sum_(s,a) d^(pi_1) (s) pi_1 (a|s) A^(pi_2) (s,a) $
令 $pi_1 = pi_2 + Delta pi$ 取一阶项得 $partial J \/ partial pi(a|s) = d^pi (s) A^pi (s,a)$, chain rule 对 $theta$ 求导即 REINFORCE 起点.\
*REINFORCE*: 起点 $d J \/ d theta = sum_(s,a) d^pi (s) A^pi (s,a) d \/ d theta pi_theta (a|s)$. *(1)* *Log-derivative trick* ($(ln f)' = f'\/f arrow f' = f (ln f)'$): $d \/ d theta pi_theta (a|s) = pi_theta (a|s) d \/ d theta ln pi_theta (a|s)$. *(2)* 代入: $d J \/ d theta = sum_(s,a) d^pi (s) pi_theta (a|s) A^pi (s,a) d \/ d theta ln pi_theta (a|s)$. *(3)* $d^pi (s) pi_theta (a|s)$ = 按 $pi_theta$ 跑 trajectory 遇到 $(s,a)$ 的频率 $arrow$ unbiased estimate:
$ g = sum_t A_t nabla_theta ln pi_theta (a_t|s_t), quad A_t = G_t - b(s_t) $
(no $T$ needed, works in POMDPs; loss $= -"mean"(A_t ln pi_theta (a_t|s_t))$ treating $A_t$ as const; in practice often drop $gamma^(t-1)$ — adds bias but helps learn late steps).\
*Baseline $b(s)$ Unbiasedness*: Goal: 对任意只依赖 $s$ 的 $b(s)$, 证 $EE_(a ~ pi_theta) [b(s) nabla_theta ln pi_theta (a|s)] = 0$. *(1)* $sum_a pi_theta (a|s) = 1$, 两边对 $theta$ 求导得 $sum_a nabla_theta pi_theta (a|s) = 0$. *(2)* Log-derivative trick: $sum_a pi_theta (a|s) nabla_theta ln pi_theta (a|s) = EE_(a ~ pi_theta) [nabla_theta ln pi_theta (a|s)] = 0$. *(3)* $b(s)$ 不含 $a$ 提出外: $EE_a [b(s) nabla_theta ln pi_theta (a|s)] = b(s) dot 0 = 0$. *Why baseline*: centers $A_t - b(s_t)$ around $0$ to cut variance (else all-pos rewards push up all actions). *Check*: $pi_theta (a_1)=sigma(theta) arrow (ln sigma)'=1-sigma, (ln(1-sigma))'=-sigma$, exp $= sigma(1-sigma)+(1-sigma)(-sigma)=0$.\
*Continuous Action Reparameterization*: $pi_theta (a|s)=cal(N)(a; mu_theta (s), sigma^2)$. *(1)* $d J \/ d theta = sum_s d^pi (s) d \/ d theta integral_a A_s (a) pi_theta (a|s) d a$. *(2)* 换元 $a = mu_theta (s) + z, z ~ cal(N)(0, sigma^2)$ ($z$ 与 $theta$ 无关): $integral_z A_s (mu_theta (s)+z) cal(N)(z) d z$. *(3)* 导数进积分 + chain rule: $d J \/ d theta = sum_s d^pi (s) integral_z A'_s (mu_theta (s)+z) nabla_theta mu_theta (s) cal(N)(z) d z$ (需可微 learned critic $A'_s (a)$ [有 bias]; REINFORCE 只需 $A$ 值).\
*Actor-critic / RLOO / GRPO*: Actor-critic learns a critic ($V$ or $Q$) to estimate $A$ (lower var, biased); RLOO/GRPO sample multiple trajectories per prompt and use mean return of the others as baseline (no critic). PPO $supset$ REINFORCE, SAC $supset$ actor-critic.
