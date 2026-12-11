*Contingency Table*: TP: actual P pred P; FP: actual N pred P; FN: actual P pred N; TN: actual N pred N. PV: predictive value;
#table(
 columns: 2,
 inset: (x: 1pt, y: 1pt),
 stroke: 0.4pt + gray,
 [*Success Rate*], [*Error Rate (1 - Success)*],
 [*TPR* (Recall) = TP / (TP + FN)], [*FNR* = FN / (TP + FN)],
 [*TNR* (Specificity) = TN / (FP + TN)], [*FPR* = FP / (FP + TN)],
 [*PPV* (Precision) = TP / (TP + FP)], [*FDR* Discovery Rate = FP / (TP + FP)],
 [*NPV* = TN / (FN + TN)], [*FOR* Omission Rate = FN / (FN + TN)],
)
*ROC*: plotting FPR(x) vs TPR(y) as threshold $tau$ down, (0,0) #sym.arrow (1,1), both non-decreasing; diagonal = random. *分组算 Fairness*: Independence 比 $s_a=("TP"+"FP")\/N_a$; Separation 比各组 TPR/FPR; Sufficiency 比各组 PPV/NPV.

= Fairness
*Types of (Un)fairness* (SILVER BULLET: monitor + better data): Distributive/Allocative, Fair Division, Procedural, Structural, Participatory, Representational, Relational/Network, Capabilities, Restorative Justice. _Independence, Separation, Sufficiency 都是 distributive fairness._\
*Terminology for fairness*: $X$: non-protected features; $A$: protected, sensitive features (gender, race), usu. categorical #sym.arrow divides data into _groups_; $Y$: true target variable, usu. impossible to get (e.g. will commit another crime / will not pay loan); $h(X, A)$ (or $H$): prediction, jointly based on $X$ and $A$, influencing decisions; base rate $p_a = P(Y=1|A=a)$; selection rate $s_a = P(H=1|A=a)$.
=== Fairness through 【Unawareness】
- *How*: model use only $X$ not $A$ #sym.arrow ensures sample w/ same $X$ gets same pred; $!=$ equal group selection rates if distrb. $X$ diff b/w subgroups
- *Problem*: $X$ may be dependent (*proxy*) on $A$; label $Y$ may expose bias or $!=$ target
=== Independence
$h(X, A) perp A$: *equal selection rate* $P(H=1|A=a)$ across groups
- *Pre*: edit labels / resample / reweight $arrow.r Y perp A$ (demographic parity).
- *In*: penalty $min_w L + lambda "MI"(A, h)$; or *invariant pred.* ($P("pred"|A)$) / *invariant representation.* ($P("last layer"|A)$) across groups via *adversary* ($min_w max_phi L(w) + lambda D(phi)$, diff. SGD `lr`s). #sym.arrow compare with guessing the "most" group.
 - _Note_: adversary failure is evidence about this adversary's capability, not proof that the distb' of $z$ are identical. Maybe it's bcuz the adversary is just weak.
- *Post*: diff. threshold $tau$ per group #sym.arrow.l.r procedural fairness, *know $A$ during decision*!
- *Problem*: lazy behavior bcuz ignores $Y$ (no correctness guarantee)
=== Separation
$h(X, A) perp A | Y$: *equal FPR & FNR* (TPR) across groups (*Equalized Odds*).
- *In*: *invariant representation.* conditioned on $Y$ ($P("last layer"|A, Y)$) — adversary sees *last layer + $Y$*, guess group
- *Post*: for $h = bb(1)("score"_w (X, A) >= tau)$, plot *ROC* per group; pick diff. $tau$ at *intersection* (#sym.arrow.l.r procedural). *No intersection*: *randomize* (mix $tau$) to pull better curve down (_leveling down_, hurts accuracy).
- *Problem*: perpetuates existing bias (dependent on historic $Y$)
=== Sufficiency
$Y perp A | h(X, A)$: *equal PPV & NPV* across groups
- equiv to *Calibration*: $P(Y = 1 | "score"_w (X, A) = tau) = tau$ i.e. score = true prob. If a classifier is calibrated _within each group_ then it's sufficient.
- *How to calibrate* (_post-training_): Fit a *monotone function* $bb(R) -> [0, 1]$ (e.g., binning / Platt scaling) *within each group* $A=a$. *Caveats*: (1) calibrating on biased data = *mimicking bias*; (2) calibration (sufficiency) incompat w/ separation
- *Fairness vs Accuracy*: adding constraint drops train acc, but test/real perf may improve (reg / unbiased target) — must test empirically. *Intersectional*: fair on race & gender separately $!=$ fair on subgroups.

== Incompatibility b/w Independence, Separation and Sufficiency
#let PPV = $"PPV"$
#let TPR = $"TPR"$
#let FPR = $"FPR"$
$PPV = (TPR dot p)\/(TPR dot p + FPR dot (1 - p))$. $p$ is base true label rate. If ensures separation, TPR and FPR each equal across groups, then if base rate $p$ is different, PPV will be different, thus not satisfying sufficiency.

= Proofs related to fairness
== Independence v.s. Sufficiency
If satisfies both independence and sufficiency #sym.arrow.l.r $A perp Y$\
Prove $P(Y=y|A=a)$ is not related to $a$:\
1. $P(Y=y|A=a) = sum_h P(Y=y|H=h, A=a) P(H=h|A=a)$\
2. Sufficiency ($Y perp A | H$): $P(Y=y|H=h, A=a) = P(Y=y|H=h)$\
3. Independence ($H perp A$): $P(H=h|A=a) = P(H=h)$\
4. Plug back to 1 gives $P(Y=y|A=a) = sum_h P(Y=y|H=h) P(H=h) = P(Y=y)$, i.e. $A perp Y$. Equiv.: diff base rates ($p_a != p_b$) $arrow$ cannot satisfy both.
== Independence v.s. Separation
Variables: binary $Y, H in {0,1}$, groups $A in {a,b}$, base rate $p_a = P(Y=1|A=a)$, selection rate $s_a = P(H=1|A=a)$. *(1)* Law of total prob: $s_a = P(H=1|Y=1,A=a) p_a + P(H=1|Y=0,A=a)(1-p_a) = TPR_a p_a + FPR_a (1-p_a)$. *(2)* Separation ($H perp A | Y$): $TPR_a = TPR$, $FPR_a = FPR$ (same across groups). *(3)* Independence ($H perp A$): $s_a = s_b arrow TPR dot p_a + FPR(1-p_a) = TPR dot p_b + FPR(1-p_b)$. *(4)* Rearrange: $(TPR - FPR)(p_a - p_b) = 0 arrow$ either $p_a = p_b$ ($A perp Y$) or $TPR = FPR$ ($H perp Y$, useless classifier).
== Separation v.s. Sufficiency
Assume Separation, $p_a != p_b$, non-trivial ($TPR > 0, FPR > 0$). *(1)* Bayes: $PPV_a = P(Y=1|H=1,A=a) = (TPR dot p_a)\/(TPR dot p_a + FPR(1-p_a))$ (Separation drops subscript $a$). *(2)* Divide top & bottom by $TPR dot p_a$: $PPV_a = 1 \/ [1 + (FPR\/TPR) dot (1-p_a)\/p_a]$. *(3)* Monotonicity: $(1-p)\/p = 1\/p - 1$ strictly decreases in $p$ and $FPR\/TPR > 0 arrow$ denom decreases $arrow PPV_a$ strictly increases in $p_a$. *(4)* $p_a != p_b arrow PPV_a != PPV_b$, contradicting Sufficiency ($Y perp A | H$). *(Escape: $FPR=0$ or $TPR=0$, perfect/constant classifier.)*
== Calibration $=>$ Sufficiency
Variables: score $S = "score"(X, A) in [0,1]$. Group calibration: $P(Y=1|S=s, A=a) = s, forall a, s$.
Since RHS $s$ does not depend on $a$: $P(Y=1|S=s, A=a) = P(Y=1|S=s)$ (and $P(Y=0|S=s, A=a) = 1 - s = P(Y=0|S=s)$), so $Y perp A | S$
