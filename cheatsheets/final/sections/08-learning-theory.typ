= Generalization and Model Selection
== Overfitting
$hat(P)(h)$ train acc, $P(h)$ true acc; $hat(h) = arg max_(h in cal(H)) hat(P)(h)$, $h^* = arg max_(h in cal(H)) P(h)$.\
1. *Optimism*: $hat(P)(hat(h)) > P(hat(h))$; train acc $-$ test acc (= test err $-$ train err).\
2. *Excess risk* (suboptimal pick): $P(h^*) - P(hat(h)) >= 0$; 【important】
*Proof*: $bb(E)[hat(P)(h)] = P(h)$ *only for fixed* $h$ ($hat(h)$ depends on data!).\
$bb(E)[hat(P)(hat(h))] = bb(E)[max_h hat(P)(h)] >= max_h bb(E)[hat(P)(h)] = P(h^*) >= bb(E)[P(hat(h))]$.
=== Method to reduce overfitting for Deep Nets
(1) *Early stopping* (2) *Weight decay* = ridge: $w <- (1 - eta lambda) w - eta nabla L$ (3) *Width*: prefer wider, can have *less* excess risk even if narrow can express boundary (even though narrow = fewer param)

= Learning Theory
*Setup.* i.i.d. $(x,y) ~ p$, train set size $N$. True risk (error) $R(h) = P(h(x) != y)$, empirical risk (train error) $hat(R)(h)$.\
*PAC (probably approximately correct):* with prob. $>= 1 - delta$ (probably), $R(h) <= epsilon$ or $|R - hat(R)| <= epsilon$ (approximately). $epsilon$ = error gap (not a prob.), $delta$ = failure prob. of the guarantee. *Realizable:* $h^* in cal(H)$ has $R(h^*)=0$; *Agnostic:* no such assumption.
== Bound proofs
*Tools*: (1) Union bound $P(A union B union ...) <= P(A) + P(B) + ...$; (2) $log(1 + x)<=x arrow (1 - epsilon)^N <= exp(-epsilon N)$; (3) Hoeffding: for fixed $h$, $P(R(h) - hat(R)(h) > epsilon) <= exp(-2 epsilon^2 N)$; (4) Kraft inequality: prefix-free code satisfies $sum_h 2^(-l(h)) <= 1$.
=== Haussler Bound proof (finite, realizable)
For a fixed bad ($hat(R)(h) = 0, R(h) > epsilon$) hypothesis $h$ satisfying $R(h) > epsilon$, for each i.i.d. sample $h$ has prob $1 - R(h) < 1 - epsilon$ to classify it correctly. Prob for $N$ samples all be correct: $P(hat(R)(h) = 0) = (1 - R(h))^N < (1 - epsilon)^N$.\
*Union bound*: for $k$ bad hypotheses, $P(union_k hat(R)(h_k) = 0) <= sum_k P(hat(R)(h_k) = 0) < k (1 - epsilon)^N <= |cal(H)| (1-epsilon)^N$.\
$log(1 - epsilon) <= -epsilon arrow (1 - epsilon)^N <= exp(-epsilon N) arrow P(union "bad") < |cal(H)| exp(-epsilon N)$. Letting $|cal(H)| exp(-epsilon N) <= delta arrow log|cal(H)| - epsilon N <= log delta$:
$ N >= 1 / epsilon (log |cal(H)| + log(1\/delta)) $
*Haussler corollary*: Fix $N, delta$, give $epsilon$: $epsilon = (1\/N) (log|cal(H)| + log(1\/delta))$, i.e. risk decreases w.r.t. $1\/N$ #sym.arrow.l.r $N prop 1\/epsilon$, halve $epsilon$ = $2N$.
== Finite, Agnostic proof
*Note that now we don't have $hat(R)(h) = 0, h in cal(H)$*. For a fixed $h$, $N hat(R)(h)$ is the sum of $N$ i.i.d. Bernoulli($R(h)$) $~ "Binomial"$. Bad event is $R(h) - hat(R)(h) > epsilon$, from Hoeffding $P("Bad") <= exp(-2 epsilon^2 N)$. Union bound over all $h in cal(H)$, now all $h$ can be bad: $P("bad") <= |cal(H)| exp(-2 epsilon^2 N)$. Let bound $= delta$ and solve for $N$: $log|cal(H)| - 2 epsilon^2 N <= log delta arrow 2 epsilon^2 N >= log|cal(H)| + log(1\/delta) arrow$ *$N >= 1\/(2 epsilon^2) (log|cal(H)| + log(1\/delta))$*, i.e. w.p. $>= 1 - delta$, $R(h) <= hat(R)(h) + epsilon$.\
*Agnostic corollary*: $epsilon^2 = 1\/(2N) (log|cal(H)| + log(1\/delta))$:
$ R(h) <= hat(R)(h) + sqrt((log |cal(H)| + log(1\/delta)) / (2N)) $
i.e. gap decreases w.r.t. $1\/sqrt(N)$ #sym.arrow.l.r $N prop 1\/epsilon^2$
=== Variant: 2-sided (PAC criterion)
Need $|R(h)-hat(R)(h)|<=epsilon, forall h$. Two bad events/hyp: $R-hat(R)>epsilon$ & $hat(R)-R>epsilon$, each $<=exp(-2epsilon^2 N)$ (Hoeffding). Union bound over $2|cal(H)|$ events: $P("bad")<=2|cal(H)|exp(-2epsilon^2 N)<=delta arrow$ *$N >= 1\/(2epsilon^2)(log|cal(H)|+log(2\/delta))$* (only adds $log 2$).
=== ERM bound (from 2-sided PAC)
On good event ($forall h, |R(h)-hat(R)(h)|<=epsilon$, w.p. $>=1-delta$): $R(hat(h)) <=^(1) hat(R)(hat(h))+epsilon <=^(2) hat(R)(h^*)+epsilon <=^(3) R(h^*)+2epsilon$, where $h^*=op("argmin")_(h in cal(H)) R(h)$. (1,3): uniform conv. in *both* directions ($arrow$ needs *2-sided*); (2): $hat(h)$ is ERM. *Why uniform*: $hat(h)$ depends on data (no single-$h$ Hoeffding).
=== Variant: Test-set & Validation bounds
*Test-set* ($M$ unseen samples): $h$ fixed *before* test set $arrow |cal(H)|=1$ (no union bound). Hoeffding $=delta arrow$ *$R(h)<=hat(R)_"test"(h)+sqrt(ln(1\/delta)\/(2M))$* w.p. $>=1-delta$. No $ln|cal(H)|$ penalty ("good estimate"); train error pays $ln|cal(H)|$ (larger $|cal(H)| arrow$ "lucky evaluation" $arrow$ "very optimistic").\
*Validation* ($M$ samples, pick best of $K$ models): pre-fixed class $|cal(H)_"val"|=K arrow$ *$R(h)<=hat(R)_"val"(h)+sqrt((ln K + ln(1\/delta))\/(2M))$*. Extra $ln K$ from selection, but $K$ small & inside $ln arrow$ only "somewhat optimistic".
== Compression Bound (non-adaptive)
Prefix-free code fixed *before* seeing data, length $l(h)$ bits. Infinite $h arrow$ allocate budget *$delta_h = delta 2^(-l(h))$*. Union bound + Kraft ($sum_h 2^(-l(h))<=1$): $P(exists h "bad")<=sum_h delta_h <= delta$. Set single-$h$ bad prob $=delta_h$ (note $ln(1\/delta_h)=ln(1\/delta)+l(h)ln 2$): with prob. $>=1-delta, forall$ representable $h$:
- *Realizable* ($hat(R)=0$): $exp(-epsilon_h N)=delta_h arrow$ *$R(h)<=(1\/N)(ln(1\/delta)+l(h)ln 2)$*
- *Agnostic*: $exp(-2epsilon_h^2 N)=delta_h arrow$ $R(h)<=hat(R)(h)+sqrt((ln(1\/delta)+l(h)ln 2)\/(2N))$\
Complex $h arrow$ looser $epsilon_h$ ("easier to achieve coarser estimate"). Finite $cal(H)$: $l(h)=log_2|cal(H)| arrow l(h)ln 2=ln|cal(H)|$ (recovers finite bounds). *Must fix language before seeing data*, else $delta_h$ depends on data & union bound fails.\
*Nested classes*: $cal(H)_1 subset cal(H)_2 subset dots$, allocate $delta_k = delta \/ 2^k$ ($sum_(k>=1) 2^(-k)=1$) $arrow$ union bound over $k$ gives $R(h) <= hat(R)(h) + sqrt((ln|cal(H)_k| + k ln 2 + ln(1\/delta))\/(2N))$ $forall k, h in cal(H)_k$.
=== Adaptive Compression, SVM & Intervals
*Adaptive*: code picks $k$ train samples + extra instructions. Selected $k$ samples aren't indep. of $h arrow$ *$N -> N-k$* ($hat(R)$ on remaining $N-k$ i.i.d. samples); *$l(h)$* includes $log_2 binom(N,k)$ (which $k$) + $log_2 N$ (if $k$ not fixed) + extra bits. Plug into non-adaptive ($k=0$ recovers non-adaptive).\
*Max-margin (SVM)*: $k$ SVs, no extra bits $arrow l(h)=log_2 binom(N,k)+log_2 N$. Realizable ($log_2(dot)ln 2=ln(dot)$): *$R(h)<=(1\/(N-k))(ln(1\/delta)+ln binom(N,k)+ln N)$*. Feature dim $d$ doesn't appear $arrow$ generalizes even if $d=infinity$ as long as few SVs. (Non-zero train error: use agnostic, omit misclassified pts.)\
*Positive intervals*: $S_cal(H)(N)=1+binom(N+1,2)=O(N^2)$ behaviors $arrow l(h)=log_2 S_cal(H)(N)$, $k<=2$ endpoints. Realizable: $R(h)<=(1\/(N-2))(ln(1\/delta)+ln S_cal(H)(N))=O((ln(1\/delta)+"VC" ln N)\/N)$. $ln S_cal(H)(N)$ acts as effective $ln|cal(H)|$.
== VC Bound & SRM
#let uparrow = sym.arrow.t
#let downarrow = sym.arrow.b
*VC Bound* (intuition): replace $|cal(H)|$ with $S_cal(H)(N)$. Sauer ($N>D="VC"(cal(H))$): $S_cal(H)(N)<=(N+1)^D arrow ln S_cal(H)(N)=O(D ln N)$. Wrap finite bounds in big-$O$
- *Realizable*: $R(h)<=O((ln(1\/delta)+"VC" ln N)\/N)$
- *Agnostic*: $R(h)<=hat(R)(h)+O(sqrt((ln(1\/delta)+"VC" ln N)\/N))$\
If $"VC"=infinity$, $ln S_cal(H)(N)=N ln 2 arrow$ doesn't converge.\
*SRM*: nested $cal(H)_1 subset cal(H)_2 subset dots$ (e.g. $d$ attrs, $l(h)=O(R^*(d))+d log_2 3$). Minimize agnostic compression bound: *$min_h hat(R)(h) + sqrt((l(h)ln 2+ln(1\/delta))\/(2N))$* (= train error + regularizer). $d uparrow arrow$ train err $downarrow$, reg $uparrow$. Fix coding/order before data.\
*Unbounded precision $b$*: Kraft needs prefix-free so decoder knows where $b$ ends. Write $l(b)=1+floor(log_2 b)$, then $l(l(b))dots$ down to const (layers in unary). Cost $O(R^*(b))$, $R^*(b)=log_2 b + log_2 log_2 b + dots$ (pos. terms), same order as $log_2 b$. Linear classifier: $approx 3b + O(R^*(b))$.\
*Intuition of VC bound*: suppose $|cal(H)_1| = 2^20$, $|cal(H)_2| = infinity$ with VC = 20. For realizable bound, finite: $log|cal(H)| = 20 log 2$, VC: $log S_cal(H)(N) approx 20 log N$. VC is larger but the bound is divided by $N$ so both $-> 0$ #sym.arrow with finite VC dim, infinite $|cal(H)|$ still converges!!
== VC Dimension & Related Definitions
*Dichotomy*: A labeling $(h(x_1), dots, h(x_N)) in {0, 1}^N$ (or ${-1, +1}^N$) realized by some $h in cal(H)$ on $N$ points $S = {x_1, dots, x_N}$.\
*Shatter*: $cal(H)$ *shatters* finite $S = {x_1, dots, x_N}$ if $cal(H)$ realizes *all* $2^N$ binary labelings of $S$, i.e., $|{(h(x_1), dots, h(x_N)) : h in cal(H)}| = 2^N$.\
*Shattering Coefficient (Growth Function)* $S_cal(H)(N)$: *max* \#distinct dichotomies $cal(H)$ realizes on *any* $N$ points: $S_cal(H)(N) = max_(|S|=N) |{(h(x_1), dots, h(x_N)) : h in cal(H)}| <= 2^N$.\
*VC Dimension* $"VC"(cal(H))$: size of *largest* finite set $S$ shattered by $cal(H)$: $"VC"(cal(H)) = max {N : S_cal(H)(N) = 2^N}$ ($infinity$ if arbitrarily large sets shattered).\
*Sauer's Lemma*: If $"VC"(cal(H)) = D < infinity$, $forall N$ (and $N >= D$ for RHS):
$ S_cal(H)(N) <= sum_(i=0)^D binom(N, i) <= ((e N) / D)^D $
(loosely $(N+1)^D = O(N^D)$). *Key*: $S_cal(H)(N)$ is either always $2^N$ ($"VC"=infinity$) or polynomial $O(N^D)$ ($"VC"=D$).
== VC dimension related proofs
=== Proof: Union of $k$ Intervals in $RR$ ($"VC"(cal(H)_k) = 2k$)
*1. Lower bound ($"VC"(cal(H)_k) >= 2k$):* Take any $2k$ distinct points $x_1 < x_2 < dots < x_(2k)$ on $RR$. Given any labeling $(y_1, dots, y_(2k)) in {+1, -1}^(2k)$, partition the $+1$ points into $m$ maximal contiguous blocks.
- Each block has $>= 1$ point ($+$), and any two adjacent blocks are separated by $>= 1$ point ($-$).
- Thus $m + (m - 1) <= 2k arrow 2m <= 2k + 1$. Since $m$ is an integer, $m <= k$.
- Cover each maximal $+$ block with one interval (unused intervals empty/disjoint). All $2^(2k)$ dichotomies realized $arrow "VC"(cal(H)_k) >= 2k$.\
*2. Upper bound ($"VC"(cal(H)_k) <= 2k$):* Let $S = {x_1, dots, x_(2k+1)} subset RR$ be *any* $2k+1$ distinct points, WLOG $x_1 < x_2 < dots < x_(2k+1)$. Consider alternating labeling $(+, -, +, -, dots, +, -, +)$ ($y_i=+1$ for odd $i$, $-1$ for even $i$).
- Suppose for contradiction $h in cal(H)_k$ (union of $k$ intervals $I_1, dots, I_k$) realizes it. There are $k+1$ positive points ($x_1, x_3, dots, x_(2k+1)$), each in some interval. By *Pigeonhole Principle*, some $I_r$ contains $>= 2$ positive points, say $x_(2i-1), x_(2j-1)$ with $i < j$.
- Since $I_r$ is an interval and $x_(2i-1) < x_(2i) < x_(2j-1)$, we get $x_(2i) in I_r arrow h(x_(2i)) = +1$, contradicting $y_(2i) = -1$. No set of $2k+1$ pts shattered $arrow "VC"(cal(H)_k) < 2k+1$.
=== Hard VC Proof Templates (Core Tricks)
- *Axis-parallel rect in $RR^2$ ($"VC"=4$, in $RR^d$: $2d$)*: *LB*: Diamond $(plus.minus 1, 0), (0, plus.minus 1)$ (in $RR^d$: $plus.minus e_i$). Bounding box of $+$ subset $P$ won't swallow $-$ pts since each pt is unique extreme in one axis. *UB*: Any $5$ pts $arrow$ pick leftmost, rightmost, topmost, bottommost ($<=4$ pts, set $E$). Label $E$ as $+$, remaining $z in.not E$ as $-$. Any box covering $E$ covers $z$.
- *Halfspaces w/ bias in $RR^2$ ($"VC"=3$)*: Fact: $+$/$-$ regions are disjoint convex sets. *LB*: 3 non-collinear pts (triangle). *UB* (any 4 pts, 3 cases): (a) 3 collinear $arrow$ middle $-$, ends $+$; (b) 1 inside triangle of other 3 $arrow$ vertices $+$, inside $-$; (c) convex quad $A B C D$ $arrow$ XOR ($A,C:+$; $B,D:-$), diagonals intersect in both regions (contradiction).
- *Halfspaces thru origin in $RR^d$ ($"VC"=d$)*: *LB*: Standard basis $e_1,dots,e_d$, set $w=(y_1,dots,y_d) arrow w^top e_i = y_i$. *UB*: Any $d+1$ pts linearly dep.: $sum a_i x_i = 0$ (WLOG $exists a_i>0$). Label $a_i>0$ as $+$, $a_i<0$ as $-$. Then $0 = w^top (sum a_i x_i) = sum a_i (w^top x_i) > 0$.
- *Halfspaces w/ bias in $RR^d$ ($"VC"=d+1$)*: Lift $tilde(x)=(x,1) in RR^(d+1), tilde(w)=(w,b)$. *LB*: $0, e_1,dots,e_d$; set $b=y_0, w_i=2y_i$ ($|2y_i|>|y_0|$). *UB*: Any $d+2$ pts $arrow tilde(x)_i in RR^(d+1)$ linearly dep.: $sum a_i tilde(x)_i = 0$, same contradiction as above.
- *Origin-centered discs ($norm(x)<=r$, $"VC"=1$)*: Reduces to 1D half-line on $u=norm(x)$. *LB*: $(1,0)$, $r=2(+)\/0.5(-)$. *UB*: Any 2 pts: if $norm(x_1)=norm(x_2)$, $(+,-)$ fails; if $norm(x_1)<norm(x_2)$, $(-,+)$ fails. *(Contrast: free-center discs in $RR^2$ $"VC"=3$.)*
- *Fixed-length $[a, a+1]$ or outside-interval ($+$ outside $[a,b]$) in $RR$ ($"VC"=2$)*: *LB*: 2 pts w/ dist $<1$. *UB*: any 3 pts $x_1<x_2<x_3$: $(+,-,+)$ fails for $[a,a+1]$; $(-,+,-)$ fails for outside-interval.
- *Monotone conjunctions on ${0,1}^d$ ($"VC"=d$)*: *UB*: *Finite class trick*: $2^"VC" <= |cal(H)| arrow "VC" <= log_2 |cal(H)|$. Here $|cal(H)|=2^d arrow "VC"<=d$. *LB*: $z^((i)) = bold(1)-e_i$ (only $i$-th bit is 0). Set $S={i: y_i=-}$.
- *Common VC trap*: Finding ONE bad set of $D$ pts does *not* prove $"VC" < D$. Must show *no* set of $D$ pts can be shattered (for *every* config, give a failing labeling).
=== Finite vs. $infinity$ VC Dimension (Quick Check)
*Key*: \# params $!=$ VC! Always check shattering or $|cal(H)|$.
- *Finite VC*: Any finite $cal(H)$ ($"VC" <= log_2|cal(H)|$, e.g., depth-2 DT on ${0,1}^5$); fixed-depth DT on $RR^d$ (even if $|cal(H)|=infinity$); fixed-arch ReLU / threshold NN; fixed-degree $k$ polynomials in $RR^d$ (linear in lifted $binom(d+k, k)$ features); union of fixed $k$ intervals ($"VC"=2k$).
- *Infinite VC ($"VC"=infinity$)*: *Unbounded-depth DT* on $RR^d$ (isolate each pt); *1-NN*; *unbounded-size NN* or *arbitrary \# intervals*; *convex polygons* in $RR^2$ ($N$ pts on circle, convex hull of $+$ pts); *$h_a (x)="sign"(sin(a x))$* (classic trap: *1 param* $a$, yet $"VC"=infinity$!); *RBF-kernel SVM* (w/o margin constraint; infinite-dim feature space).
