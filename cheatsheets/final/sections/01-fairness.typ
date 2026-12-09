*Contingency Table*: TP: actual P pred P; FP: actual N pred P; FN: actual P pred N; TN: actual N pred N. PV: predictive value;
#table(
  columns: 2,
  inset: (x: 3pt, y: 2pt),
  stroke: 0.4pt + gray,
  [*Success Rate*], [*Error Rate (1 - Success)*],
  [*TPR* (Recall) = TP / (TP + FN)], [*FNR* = FN / (TP + FN)],
  [*TNR* (Specificity) = TN / (FP + TN)], [*FPR* = FP / (FP + TN)],
  [*PPV* (Precision) = TP / (TP + FP)], [*FDR* Discovery Rate= FP / (TP + FP)],
  [*NPV* = TN / (FN + TN)], [*FOR* Omission Rate = FN / (FN + TN)],
)
*ROC*:

= Fairness

== Ways to achieve fairness

* Terminology for fairness*: $X$: non-protected features; $A$: protected, sensitive features (gender, race), usu. categorical #sym.arrow divides data into _groups_; $Y$: true target variable, usu. impossible to get (e.g. will commit another crime / will not pay loan); $h(X, A)$: prediction, jointly based on $X$ and $A$, influencing some decisions (e.g. will refuse bail / loan)

=== Fairness through 【Unawareness】

- *How*: model use only $X$ not $A$ #sym.arrow ensures sample w/ same $X$ gets same pred; $!=$ equal group selection rates if distrb. $X$ diff b/w subgorups
- *Problem*: feature $X$ might be dependent (*proxy*) on $A$; label $Y$ might expose past bias or $!=$ target

=== Independence
$h(X, A) perp A$: ensures *same selection rate* / rejection rate for all groups $P(h(X, A) = 1 | A = a) = p, forall a$.  *ignores $Y$* so no guarantee of correctness!\
- *How*: (1) _before training_: edit labels, delete/replicate examples, reweight examples so that $Y perp A$ (demographic parity); (2) _during training_: add $ M I (A, h)$ as penalty (like ridge terms), so $min_w "loss" + lambda M I (A, h)$; (3) _after training_: different threshold for different groups #sym.arrow.l.r procedural fairness

=== Separation
$h(X, A) perp A | Y$: ensures *equal TPR and FPR* across all groups
=== Sufficiency
