*Contingency Table*: TP: actual P pred P; FP: actual N pred P; FN: actual P pred N; TN: actual N pred N. PV: predictive value;
#table(
  columns: 2,
  inset: (x: 1pt, y: 1pt),
  stroke: 0.4pt + gray,
  [*Success Rate*], [*Error Rate (1 - Success)*],
  [*TPR* (Recall) = TP / (TP + FN)], [*FNR* = FN / (TP + FN)],
  [*TNR* (Specificity) = TN / (FP + TN)], [*FPR* = FP / (FP + TN)],
  [*PPV* (Precision) = TP / (TP + FP)], [*FDR* Discovery Rate= FP / (TP + FP)],
  [*NPV* = TN / (FN + TN)], [*FOR* Omission Rate = FN / (FN + TN)],
)
*ROC*: plotting FPR(x) vs TPR(y) as threshold $tau$ down, (0,0) #sym.arrow (1,1), both non-decreasing; diagonal = random.

= Fairness
*Types of (Un)fairness* (SILVER BULLET: monitor + better data)\
_越靠上越容易指标衡量，越靠下越需要社会学、causal inference、产品设计_\
_Independence, Separation, Sufficiency 都是 distributive fairness_
#table(
  columns: (1.2fr, 1.35fr, 2fr),
  inset: (x: 1pt, y: 1pt),
  stroke: 0.4pt + gray,
  [*Type*], [*核心解释*], [*AI 例子 / 指标*],
  [*Distributive or Allocative*], [资源/负担分配\ （需求同质）], [贷款、录取、简历筛选],
  [*Fair Division*], [调和不同偏好/诉求（需求异质）], [网约车派单、多方匹配\ (Envy-free, Proportionality)],
  [*Procedural*], [决策流程一致、无偏见], [特征合法性、拒贷申诉\ (Individual, Recourse)],
  [*Structural*], [制度设计阻碍公平（即使局部公平）], [预测性警务循环、历史花费代病情 (Causal)],
  [*Participatory*], [决策中的公平代表权], [受影响者参与指标选择、AI治理],
  [*Representational*], [形象描绘公平准确], [搜CEO全是白男、深色皮肤人脸高误识率],
  [*Relational or Network*], [公平获取信息与人脉], [人脉推荐圈层固化、高薪广告只推男性],
  [*Capabilities*], [能力范围内的行动自由/选择权], [教育AI过早贴标签、语音助手听不懂口音],
  [*Restorative Justice*], [弥补历史不公], [平权倾斜 (Affirmative Action)、定向扶持],
)
* Terminology for fairness*: $X$: non-protected features; $A$: protected, sensitive features (gender, race), usu. categorical #sym.arrow divides data into _groups_; $Y$: true target variable, usu. impossible to get (e.g. will commit another crime / will not pay loan); $h(X, A)$: prediction, jointly based on $X$ and $A$, influencing some decisions (e.g. will refuse bail / loan)\

=== Fairness through 【Unawareness】

- *How*: model use only $X$ not $A$ #sym.arrow ensures sample w/ same $X$ gets same pred; $!=$ equal group selection rates if distrb. $X$ diff b/w subgorups
- *Problem*: feature $X$ might be dependent (*proxy*) on $A$; label $Y$ might expose past bias or $!=$ target

// === Independence
// $h(X, A) perp A$: ensures *same selection rate* / rejection rate for all groups $P(h(X, A) = 1 | A = a) = p, forall a$.  *ignores $Y$* so no guarantee of correctness!\
// - *How*: (1) _before training_: edit labels, delete/replicate examples, reweight examples so that $Y perp A$ (demographic parity); (2) _during training_: add $"MI"(A, h)$ as penalty (like ridge terms), so $min_w "loss" + lambda "MI"(A, h)$; or enforce *invariant pred.* ($P("pred"|A)=P("pred"|B)$) / *invariant rep.* ($P("last layer"|A)=P("last layer"|B)$, high-dim but directly independent process) via *adversarial learner* (discriminator $phi$ guesses group: $min_w max_phi L(w) + lambda D(phi)$, hard to opt., diff. SGD learning rates); (3) _after training_: different threshold for different groups #sym.arrow.l.r procedural fairness. (_Note_: train-time indep. only, noise/shift affects test-time #sym.arrow.r monitoring!)

// === Separation
// $h(X, A) perp A | Y$: ensures *equal FPR and FNR* (i.e., TPR) across all groups (*Equalized Odds*).
// - *How*: (1) _during training_: *invariant rep.* conditioned on $Y$, i.e., $P("last layer"|A, Y) = P("last layer"|B, Y)$ via *adversarial learner* (discriminator sees both last layer & true label $Y$ to predict group); (2) _after training_: for score-based $h(X, A) = bb(1)("score"_w(X, A) >= tau)$, plot *ROC curves* (TPR vs. FPR across diff. $tau$) per group & pick diff. $tau$ to land on their *intersection* (#sym.arrow.l.r procedural fairness).
// - *No intersection?* Use *randomization* (mix thresholds) to pull the better group's curve *down* into the area under its ROC curve (#sym.arrow.r _leveling down_, degrades accuracy of the better group).

=== Independence
- *Pre*: edit labels / resample / reweight $arrow.r Y perp A$ (demographic parity).
- *In*: penalty $min_w L + lambda "MI"(A, h)$; or *invariant pred.* ($P("pred"|A)$) / *invariant representation.* ($P("last layer"|A)$) across groups via *adversary* ($min_w max_phi L(w) + lambda D(phi)$, diff. SGD `lr`s). #sym.arrow compare with guessing the "most" group.
  - _Note_: adversary failure is evidence about this adversary's capability, not proof that the distb' of $z$ are identical. Maybe it's bcuz the adversary is just weak.
- *Post*: diff. threshold $tau$ per group #sym.arrow.l.r procedural fairness, *need to know $A$ during decision*!
- *Problem*: lazy behavior bcuz ignores $Y$ (no correctness guarantee)

=== Separation
$h(X, A) perp A | Y$: *equal FPR & FNR* (TPR) across groups (*Equalized Odds*).
- *In*: *invariant representation.* conditioned on $Y$ ($P("last layer"|A, Y)$) — adversary sees *last layer + $Y$*, guess group
- *Post*: for $h = bb(1)("score"_w (X, A) >= tau)$, plot *ROC* per group; pick diff. $tau$ at *intersection* (#sym.arrow.l.r procedural). *No intersection*: *randomize* (mix $tau$) to pull better curve down (_leveling down_, hurts accuracy).
- *Problem*: perpetuates existing bias (dependent on historic $Y$)

=== Sufficiency
$Y perp A | h(X, A)$: *equal PPV & NPV* across groups
- equiv to *Calibration* : $P(Y = 1 | "score"_w(X, A) = tau)$ i.e. score = true prob. If a classifier is calibrated _within each group_ then it's sufficient.
- *How to calibrate*(_post-training_): Fit a *monotone function* $bb(R) -> [0, 1]$ (e.g., binning / Platt scaling) *within each group* $A=a$. *Caveats*: (1) calibrating on biased data = *mimicking bias*; (2) calibration (sufficiency) incompt w/ seperation

== Incompatibility b/w Independence, seperation and Sufficiency
#let PPV = $P P V$
#let TPR = $T P R$
#let FPR = $F P R$
$ PPV = (TPR dot p) / (TPR dot p + FPR dot (1- p)) $
p is base true label rate. if ensures separation, TPR and FPR each equal across groups, then if base rate $p$ is different, PPV will be different, thus not satisfying sufficiency
