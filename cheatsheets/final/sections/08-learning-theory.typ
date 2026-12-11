= Generalization and Model Selection
== Overfitting
$hat(P)(h)$ train acc, $P(h)$ true acc; $hat(h) = arg max_(h in cal(H)) hat(P)(h)$, $h^* = arg max_(h in cal(H)) P(h)$.
1. *Optimism*: $hat(P)(hat(h)) > P(hat(h))$; train acc $-$ test acc (= test err $-$ train err).
2. *Excess risk* (suboptimal pick): $P(h^*) - P(hat(h)) >= 0$; noise lets slightly-worse $h$ win on train.
(2) is what matters; (1) harmless if it doesn't change the ranking.
*Proof*: $bb(E)[hat(P)(h)] = P(h)$ *only for fixed* $h$ ($hat(h)$ depends on data!).
$bb(E)[hat(P)(hat(h))] = bb(E)[max_h hat(P)(h)] >= max_h bb(E)[hat(P)(h)] = P(h^*) >= bb(E)[P(hat(h))]$.\
Strict iff w.p. $> 0$ some $h != h^*$ beats $h^*$ on sample (models always agree $=>$ gap 0).\
Same for *val*: pick best of many ckpts/hparams $=>$ val acc optimistic $=>$ report on untouched test.
=== Method to reduce overfitting for Deep Nets
- *Early stopping*
- *Weight decay* = ridge: $w <- (1 - eta lambda) w - eta nabla L$.
- *Width*: prefer wider, can have *less* excess risk even if narrow can express boundary (even though narrow = fewer param)

= Learning Theory
*Setup.* i.i.d. $(x,y) ~ p$, train set size $N$. True risk $R(h) = P(h(x) != y)$, empirical $hat(R)(h)$. Errors: train / validation / test / true. *PAC:* w.p. $>= 1 - delta$ (over draw of train set: "probably"), $R(h) <= epsilon$ or $|R - hat(R)| <= epsilon$ ("approximately correct"). $epsilon$ = error gap (not a prob.), $delta$ = failure prob. of the guarantee. *Realizable:* some $h^* in cal(H)$ has $R(h^*)=0$; *agnostic:* no such assumption.
#table(
  columns: 2, inset: 1.5pt, stroke: 0.3pt,
  [*Setting*], [*w.p.* $>= 1-delta$],
  [finite, realizable, $hat(R)(h)=0$], [$R(h) <= (ln|cal(H)| + ln(1\/delta))\/N$; \ $N >= 1/epsilon (ln|cal(H)| + ln 1/delta)$],
  [finite, agnostic, all $h$], [$R(h) <= hat(R)(h) + sqrt((ln|cal(H)| + ln(1\/delta))\/(2N))$;\ $N >= 1/(2 epsilon^2)(ln|cal(H)| + ln 1/delta)$],
  [compression, $L(h)$ bits], [replace $ln|cal(H)|$ by $L(h) ln 2$\ (prefix code, chosen before data)],
  [VC dim $D$], [$ln|cal(H)| -> O(D ln N)$:\ $R <= hat(R) + O(sqrt((D ln N + ln(1\/delta))\/N))$;\ realizable $O((D ln N + ln 1\/delta)\/N)$],
)
Realizable: $1\/N$ rate; agnostic: $1\/sqrt(N)$ (need $approx$ quadratically more data). Bigger $cal(H)$ $->$ lower bias, looser bound (variance) $->$ motivates regularization / simpler $h$. \
*Haussler proof:* fix bad $h$ ($R(h) > epsilon$); $P(hat(R)(h)=0) <= (1-epsilon)^N <= e^(-epsilon N)$; union bound over $<= |cal(H)|$ bad $h$: $|cal(H)| e^(-epsilon N) <= delta$ $->$ solve for $epsilon$ or $N$. Agnostic: Hoeffding $P(|R - hat(R)| > epsilon) <= 2 e^(-2 N epsilon^2)$ + union bound. \
*Compression proof:* Kraft $sum_h 2^(-L(h)) <= 1$; give each $h$ failure budget $delta 2^(-L(h))$. Example-based code: describe $h$ by $k$ of the training examples ($log_2 binom(N, k)$ bits), test on the other $N-k$ (e.g. support vectors). \
*Growth function* $S_(cal(H))(N)$ = max over $N$ points of \#distinct labelings $cal(H)$ produces ($<= 2^N$). *Shatter:* all $2^N$ labelings realized. *VC dim* = size of largest set that can be shattered ($infinity$ if arbitrarily large). \
*Prove $"VC" = D$:* (1) *exhibit some* set of $D$ points that is shattered (you pick the configuration!), and (2) show *no* set of $D+1$ points is shattered (for *every* configuration find one labeling that fails). One bad configuration of 3 points does *not* show VC $< 3$. \
*Sauer's lemma:* if VC $= D$, $S_(cal(H))(N) <= sum_(j=0)^D binom(N, j) <= (e N\/D)^D = O(N^D)$ for $N >= D$; for $N <= D$ it's $2^N$. So growth is polynomial, not exponential $->$ infinite $cal(H)$ can still generalize.
#table(
  columns: 3, inset: 1.5pt, stroke: 0.3pt,
  [*Class*], [*VC*], [*why / growth fn*],
  [threshold $x > a$ (half-line)], [1], [$S(N) = N+1$; can't label left `+`, right `-`],
  [interval, + inside], [2], [`+ - +` fails; $S(N) = binom(N+1, 2) + 1$],
  [interval, either side +], [3], [`+ - + -` fails],
  [halfspace in $RR^2$ / $RR^d$], [3 / $d+1$], [$d$ if through origin; 4 pts: XOR / point in hull fails],
  [axis-aligned rectangles $RR^2$], [4], [diamond of 4 shattered; 5 pts: inner one fails],
  [finite $cal(H)$], [$<= log_2 |cal(H)|$], [need $2^D$ distinct $h$],
)
*HW6 facts:* disjunction class $cal(H)_1 or cal(H)_2$: $S_(cal(H)^*)(m) <= S_(cal(H)_1)(m) S_(cal(H)_2)(m)$ (each labeling determined by a pair). If $d^*$ points shattered: $2^(d^*) <= S(d^*)^2 <= (e d^*\/d)^(2d)$ $=>$ $d^* = O(d log d)$.
