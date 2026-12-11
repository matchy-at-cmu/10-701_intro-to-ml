

= Overfitting happens when we estimate a complex model's performance
using noisy, limited-size training data#underline[ \ ]2 main effects:
(denote “selected model” as $h$.
<overfitting-happens-when-we-estimate-a-complex-models-performance-using-noisy-limited-size-training-data-2-main-effects-denote-selected-model-as-h.>
\(1). We tend to be optimistic about the selected model's performance:
$hat(upright(P)) (upright(h)) upright(lt.double P) (upright(h))$\; (2).
We'll tend to pick a #underline[suboptimal] model
$upright(P) (upright(h)^(*)) upright(lt.double P) (upright(h))$\(better
interpretation: $h$ might have only slightly worse
$upright(P) (upright(h))$ than $upright(P) (upright(h)^(*))\,$ so on a
noisy training dataset is very likely for us to see
$hat(upright(P)) (upright(h)) lt.double hat(upright(P)) (upright(h)^(*))$by
chance but in fact
$upright(P) (upright(h)^(*)) upright(lt.double P) (upright(h))$) We
cannot measure these 2 measurements, so use:
$hat(upright(P)) (upright(h)) lt.double upright(P)_(upright("test")) (upright(h)) upright(a)$
\ Overfitting calculation:$upright(P -) hat(upright(P))$\(e.g. test err
-- train err)

= Underfitting high error, overfitting is absent or minimal, another
method can get better $hat(P)$ while still limiting overfittingmodel too
simple
<underfitting-high-error-overfitting-is-absent-or-minimal-another-method-can-get-better-hatp-while-still-limiting-overfittingmodel-too-simple>
== Overfitting proof using expectations
<overfitting-proof-using-expectations>
Let $hat(upright(P)) (upright(h))$ be a model h's training accuracy and
$upright(P) (upright(h))$ be its true accuracy on test/new data. For any
fixed h the training measurement is unbiased:
$bb(E) [hat(P) (h)] = P (h)$. For every training set, its highest
measured accuracy is at least the accuracy of any particular fixed $h$:
$max_(h in cal(H)) hat(P) (h) gt.eq hat(P) (h)\,forall h in cal(H)$.
Take expectation on both sides:
$bb(E) [max_(h in cal(H)) hat(P) (h)] gt.eq bb(E) [hat(P) (h)]$. LHS
does not depend on which fixed $h$ we chose. Since the inequality holds
for every $h$, it also holds for $max$ of RHS:
$bb(E) [max_(h in cal(H)) hat(P) (h)] gt.eq max_(h in cal(H)) bb(E) [hat(P) (h)] = max_(h in cal(H)) P (h)$.
Suppose $h^(*)$ is the unknown best hypothesis in $cal(H)$, then
$max_(h in cal(H)) P (h)$ is just $P (h^(*))$. During training, we
choose $hat(h) = arg max_(h in cal(H)) hat(P) (h)$, so
$hat(P) (hat(h)) = max_(h in cal(H)) hat(P) (h)$, i.e.
$bb(E) [hat(P) (hat(h))] = P (hat(h)) gt.eq P (h^(*))$, overfitting!

== Factors that increase overfitting
<factors-that-increase-overfitting>
+ \# of distinct models in $cal(H)$ (complexity of $cal(H)$)

+ How many models are near optimal

+ How much error in each model eval / how big is our training set / how
  much var in training labels

== How to limit overfitting
<how-to-limit-overfitting>
Just get more training data; 2. Limit model complexity (see table below)

#figure(
  align(center)[#table(
    columns: (19.63%, 13.22%),
    align: (auto,auto,),
    table.header([+ limit $lr(|cal(H)|)$ for a finite model class

      + limit \# of nonzero weights in a linear model

      + limit precision of weights (i.e. finding a group of similar
        models that do ok)

      + limit bit length of model description

      + #strong[Regularize]: limit norm of weight vector], [#underline[Complexity
      for modern models]

      deep NN: #strong[↑ \# of weights ↓ overfitting]\; need new
      measures of simplicity: large margin, low sharpness, few training
      iters.\.],),
    table.hline(),
  )]
  , kind: table
  )

= Information theory related concepts
<information-theory-related-concepts>
== Why measure information?
<why-measure-information>
Information can measure complexity of our models (simple model = needs
fewer bits to specify); “learning as compression”: communicate lots of
bits about our data (accurate labels for many examples) using only a few
bits of hypothesis (+ msg encoding based on error rate)

== Prefix property
<prefix-property>
Guaranteeing the codeword in a codebook is not a prefix of another word
(encoding with path to leaves in a binary tree) no need to decide for
waiting

= Shannon bound (a lower bound)
<shannon-bound-a-lower-bound>
If a message occurs at prob $p_i$, the best encoding for that msg will
be

$gt.eq log_2 1 / p_i$ bits on average.

= \(Shannon) Entropy (usu. denote as $H$)
<shannon-entropy-usu.-denote-as-h>
$H = - sum_i p_i log_2 p_i$ entropy of distrib. p

equiv: expected msg length (sum over all pssle msg) Note the negative
sign! Can also use different base: ($log_2$: bits, $log_10$: digits,
$ln$: nats)

= Cross entropy (between p and q)
<cross-entropy-between-p-and-q>
$- sum_i p_i log q_i$ expectation over true distrb. P

equiv: expected msg length but using wrong encoding

\(encoding msg w/ wrong distrb., now avg msg len is $- log q_i$bits
instead of $- log p_i$ bits likely longer

= #strong[K]ullback-#strong[L]eibler divergence
<kullback-leibler-divergence>
Also: relative entropy (b/w p and q)

\$\$D\_{\\text{KL}}\\left(p∥q\\right) = \\sum\_{i}p\_{i}\\log\_{2}\\frac{p\_{i}}{q\_{i}}\\left(\\geq 0, = ⟺q = p\\right)\$\$

equiv: price (\# of extra bits) paid for inaccurate info

= Mutual Information (MI or I)
<mutual-information-mi-or-i>
$ I (X\;Y) = H (X) - H (X\|Y) = H (Y) - H (Y\|X) = H (X) + H (Y) - H (X\,Y) $

$ I (X\;Y) = H (Y) - sum_(x in X) P (X = x) H\(Y\|X = x\) $

== Bound for learning theory
<bound-for-learning-theory>
Idea: whatever compression we see for our training set we're likely not
to do much worse on unseen future test exampes (=model we trained will
have similar perf on test data regardless of model type)

Observed cost = (amortized) cost for transmitting $h$ + observed train
error

Idea: with high prob, coding cost per example on training set
satisfies
// #box(image("media/image1.png", height: 0.24776465441819773in, width: 2.1313134295713034in))

= Inductive Bias
<inductive-bias>
#figure(
  align(center)[#table(
    columns: (16.43%, 16.43%),
    align: (auto,auto,),
    table.header(table.cell(rowspan: 2)[== I.B. for decision trees:
      <i.b.-for-decision-trees>
      + Divide space into nested regions

      + Piecewise constant in regions

      + Axis-parallel splits (not easy to learn curved/tilted decision
        boundary)

      + Decisions expressed as simple rules], [== I.B. for Perceptron
      <i.b.-for-perceptron>
      Examples have similar scales & are separable with high margin (and
      low violation)],
      [== I.B. for Logistic regression
      <i.b.-for-logistic-regression>
      A preference toward high margin],),
    table.hline(),
  )]
  , kind: table
  )

= Train & Validation & Test set
<train-validation-test-set>
Train: learn the model; Val (hold-out set): imitate the test set, model
selection; test: final evaluation;

== Caveats: hidden dependence
<caveats-hidden-dependence>
Assume i.i.d. but examples are probably not (e.g. changes over time,
measurements taken from nearby plots of land, surveys given by diff ppl)
information leakage (overfit), breaks iid assumption

=== How to mitigate hidden dependence
<how-to-mitigate-hidden-dependence>
+ #strong[Block randomization]: have info about dependence (e.g.
  timestamp, survey maker), so we randomize blocks of related examples
  to train/val/set (e.g. all Alice's survey go to val) 2.
  #strong[Shuffle] before partitioning

== Caveat: tension b/w train/test/val cross validation
<caveat-tension-bw-traintestval-cross-validation>
Tension: want big train for better initial learning, big val for better
tuning, big test for accurate eval.\.\.

#strong[Idea]: split data into $k$ folds, repeatedly train on some and
validate on others; if $k = N$: leave-one-out CV(LOOCV), each point is
its own fold; we train on \$D\_{\\text{train}}\\F\$ for each fold $F$
and eval on $F$, and we track avg perf over folds, retrain on all folds,
return best (or return all trained as #underline[ensemble])

= Decision trees
<decision-trees>
question in each node, #underline[answer in each edge;] 2.answers are
mutual exclusive and exhaustive 3. question splits data into 2 or more
pieces 3. leaf predict

== How to learn a decision tree (greedy)
<how-to-learn-a-decision-tree-greedy>
pick the split \@ root根据#strong[split criterion]

common split criteria: min train error, max mutual info, min Gini
impurity

recursively learn left & right child, using the appropriate subset; 3.
stop if stopping criterion; 4. \@ leaf, use majority voter

== Decision tree learning pseudo code
<decision-tree-learning-pseudo-code>
function learn(X, y):

if stopping criterion:

n \<- new leaf

n.prediction = majority(y)

else:

splits \<- list of allowed split tests

for s in splits

criterion\[s\] \<- eval(X, Y, s)

best\_s \<- argmax(criterion)

mask \<- apply best\_s to X to get T/F in rows

n \<- new node

n.split = best\_s

n.left \<- learn(X\[mask,:\], y\[mask\])

n.right \<- learn(X\[\~mask,:\], y\[\~mask\])

return n

== Avoid overfitting in decision trees
<avoid-overfitting-in-decision-trees>
Tree complexity measures: depth, \# of nodes / leaves, size (\# of
examples within) of leaf; Proposals for #strong[limiting tree
complexity]: 1. Limit max depth/min leaf size; 2. Limit split criterion
(e.g. no split if info gain low) 3. #strong[Grow + prune]

== Prune (Reduced error pruning)
<prune-reduced-error-pruning>
+ Split data into 2: training & #underline[validation] set

+ Grow the full tree under train set

+ Repeated prune the tree

  - Eval each split using a validation set by comparing the validation
    error w/ or w/o the split

  - \(Greedily) remove the split that most decreases the validation
    error rate

  - Stop if no splits improve val err, otherwise repeat

== Regression tree
<regression-tree>
Outputs $bb(R)$. In leaf: predict mean; 函数图像是分段的常函数直线！

Split criterion: prediction error
$sum_(upright("examples") upright(" ") i) (y_i - hat(y)_i)^2$

= Nearest-Neighbors (NN), kNN methods
<nearest-neighbors-nn-knn-methods>
Train: it's all in the data (nonparametric method)

Test: look up the $k$ nearest training points

- Classification: majority vote on neighbor's labels

- Regression: average label over neighbor

1-NN = nearest neighbor

== Voronoi diagram (decision boundary of NN)
<voronoi-diagram-decision-boundary-of-nn>
Each cell contains 1 train examples

Voronoi diagram = decision boundary of 1NN.

Decision boundary can be “wiggly”, depending on k. small k: complex
boundary, overfitting; large k: smooth boundary

For kNN, if we don't have LOOCV, while calculating train error for point
x, we include the label of itself in nearest neighbor also!! (e.g. if
1NN train error = 0)

// #box(image("media/image2.png", height: 1.3863637357830272in, width: 1.6164446631671041in))

A

Voronoi line

\(decision boundary)

Hyperparameters: $k$ and distance measures

= Probability Reminders
<probability-reminders>
#underline[Distributions]: assign numbers to atomic events so that if we
assign 0.23, the event happens 23% of the time (can be discrete or
continuous)

A #strong[probability distribution] $upright(bold(p))$ (#strong[aka
probability mass function]) maps #strong[discrete] atomic events to
$bb(R)$ with

+ $p (a) gt.eq 0\,forall a = upright("atomic event")$\; 2.
  $sum_(a in cal(U)) p (a) = 1$\(prob sum to 1 over universe U)

#underline[Density]: assign numbers to atomic events so that
#strong[integrating] over atomic events yield a probability.

A probability density function $p$ maps continuous atomic events to
$bb(R)$ with:

+ $p (a) gt.eq 0$\; 2. $integral_(a in cal(U)) p (a) d a = 1$

Note: 1. for discrete distribution, pmf(a=a0) = P(a=a0),
就是a=a0这个事件发生的概率; but for continuous distribution, P(a=a0)
(probability of any atomic event in a continuous distrib) is 0 (cuz we
have uncountable infity num of events)

#block[
#set enum(numbering: "1.", start: 2)
+ For pdf, p(a) does not need to be \<1, e.g. if we have
  $upright("Uniform") (0\,0.1)$, p(a) is actually 10, but it is not the
  probability per se. we need to integrate to get probability. It acts
  like “derivative” of probability.
]

=== Bayes Rule
<bayes-rule>
Note this works both for probability and pmf / pdfs!

$ p (Y\|X) = frac(p (X\|Y) p (Y), p (X)) P (theta\|X) = frac(P (X\|theta) P (theta), P (X)) $

$P\(Y\|X\)$: posterior; $P\(Y\)$: prior probability; $P\(X\)$: marginal
prob / evidence

=== Properties of $bb(E)$ and Sum and Var
<properties-of-mathbbe-and-sum-and-var>
#figure(
  align(center)[#table(
    columns: (15.85%, 17.11%),
    align: (auto,auto,),
    table.header(table.cell(align: center)[Summation], table.cell(align: center)[Expectation],),
    table.hline(),
    [Linearity: $sum\(x_i + y_i\)= sum x_i + sum y_i$

    Homogeneity: $sum (c dot.op x_i) = c sum x_i$

    常数累加:
    $sum_(i = 1)^n c = n dot.op c$], table.cell(rowspan: 2)[Linearity:
    $bb(E) [X + Y] = bb(E) [X] + bb(E) [Y]$

    Homogeneity: $bb(E) [c dot.op X] = c bb(E) [X]$

    常数期望: $bb(E) [c] = c$

    Bound: $min X lt.eq bb(E) [X] lt.eq max X$

    If X, Y 独立, $bb(E) [X Y] = bb(E) [X] dot.op bb(E) [Y]$

    Jensen不等式 if f convex, then:

    $f (bb(E) [X]) lt.eq bb(E) [g (X)]$,e.g.
    $(bb(E) [X])^2 lt.eq bb(E) [X^2]$

    Law of total expectation:

    $ bb(E) [X] = bb(E)_Y [bb(E)_(X\|Y) [X\|Y]] $],
    [方差公式$upright("Var") (X) = bb(E) [(X - bb(E) [X])^2]$

    $ V a r (X) = bb(E) [X^2] - (bb(E) [X])^2 $

    独立变量(cov = 0)

    $ upright("Var") (X upright(bold(plus.minus)) Y) = upright("Var") (X) + upright("Var") (Y) $

    $ upright("Var") (a X + b) = a^2 upright("Var") (X) $],
  )]
  , kind: table
  )

= Probabilistic ML
<probabilistic-ml>
Idea: assume data gets produced from dstrb. w/ some params, e.g.
$x^((i)) tilde.op cal(N) (mu\,I)$,
$y^((i)) tilde.op cal(N) (w^T x^((i)) + b\,0.1^2)$ (generative story),
the ML process equiv to learning (some of) the params 可以用概率描述obj
func

\(MLE and MAP are 2 obj func use to choose param)

== Maximum Likelihood Estimation (MLE)
<maximum-likelihood-estimation-mle>
equiv: choose the model that #underline[best explains the observed data]

Likelihood:
$theta^(upright("MLE")) = arg max_theta product_(t = 1)^N P (x^((t))\|theta) = arg max_theta P (X\|theta)$

Conditional likelihood:
$theta^(upright("MLE")) = arg max_theta P (y\|X\,theta)$

We use conditional likelihood when we don't care the dstrb. that
generates X (and hence don't want to learn those params, but only learn
y's distrib)

== Maximum A Posteriori (MAP)
<maximum-a-posteriori-map>
$ theta^(upright("MAP")) = arg max_theta P (theta) P (X\|theta) $

=== How to find MLE and MAP
<how-to-find-mle-and-map>
Generally: 写出公式然后对其 take negative log($times arrow.r +$, make
convex), 然后take derivative and set derivative to 0 get min

=== Caveat for MAP: Conjugate Prior
<caveat-for-map-conjugate-prior>
Suppose likelihood subjects to certain distribution p, and we choose
prior to be a certain type of distribution q, if after calculation,
posterior is also of distribution q, we call this prior distribution q
is a conjugate prior of p.

e.g. Beta prior Bernoulli likelihood Beta posterior

Conjugate prior makes posterior calculation easy:

Prior:
$upright("Beta") (alpha\,beta) = theta^(alpha - 1) (1 - theta)^(1 - beta)$
Bernoulli: k head, n-k tail directly write posterior as
$upright("Beta") (alpha + k\,beta + n - k)$ (ofc need to find
常数来保证积分=1)

Common conjugate prior: Normal prior Normal likelihood Normal posterior;
Gamma prior Exponential likelihood Gamma posterior

=== Why those two estimates work?
<why-those-two-estimates-work>
Both #underline[consistent]: under weak assumptions, $theta arrow.r$
true val as $lr(|D|) arrow.r oo$. (MAP is MLE under $oo$, and MLE works
because of law of large number + Dkl)

Advantages: MLE: no need to consider prior; MAP: prior can pull back
estimates to our “expectation” more reliable, ↓ variance

Connections: MAP = regularized MLE (if regularizer = log(piror)), but
MLE can use non log prior regularizer (frequentist view: adding bias to
estimate)

= Linear Regression
<linear-regression>
Data: $x^((t)) in bb(R)^d$, label $y^((t)) in bb(R)$

Model: Predict
$hat(y)^((t)) = w dot.op x^((t)) + b = sum_i w_i x_i^((t)) + b$,
objective: minimize sum of squared errors
$sum_(t = 1)^N (y^((t)) - hat(y)^((t)))^2$ + regularizer, optimizer: 1.
exact solution / normal equations (直接求导然后找零点); 2. Iterative
optimize e.g. grad descent

Caveat: can omit $b$ if we have a constant feature

Caveat: can add “1/2” to SSE for easy derivative while doing exact
solution

Caveat: SSE is actually MLE of linear regression

== Proof of SSE = MLE of linear regression
<proof-of-sse-mle-of-linear-regression>
$ P (y^((t))\|x^((t))\,w) = 1 / sqrt(2 pi sigma^2) exp (- frac((y^((t)) - w dot.op x^((t)))^2, 2 sigma^2)) $

Assume i.i.d., the L(w) = prod over P(y(t)|x(t),w), take log on both
sides:

$ log L (w) = sum_(t = 1)^N log P = - N / 2 log (2 pi sigma^2) - frac(1, 2 sigma^2) sum_(t = 1)^N (y^((t)) - w dot.op x^((t)))^2 $

Then we get MLE of w which is just minimizing SSE

$ w^(upright("MLE")) = arg min_w sum_(t = 1)^N (y (t) - w dot.op x^((t)))^2 $

=== Matrix form proof
<matrix-form-proof>
Define model: $hat(upright(bold(y))) = upright(bold(X w))$, where
$upright(bold(y)) in bb(R)^N$, $upright(bold(X)) in bb(R)^(N times d)$,
$upright(bold(w)) in bb(R)^d$

Suppose
$upright(bold(y)) divides upright(bold(X))\,upright(bold(w)) tilde.op cal(N) (upright(bold(X w))\,thick sigma^2 upright(bold(I))_N)$,
then we have (multivariate gaussian)

$ P (upright(bold(y)) divides upright(bold(X))\,upright(bold(w))) = frac(1, (2 pi)^(N\/2) lr(|upright(bold(Sigma))|)^(1\/2)) exp (- 1 / 2 (upright(bold(y)) - upright(bold(X w)))^T upright(bold(Sigma))^(- 1) (upright(bold(y)) - upright(bold(X w)))) $

For $upright(bold(Sigma)) = sigma^2 upright(bold(I))_N$,
$det (upright(bold(Sigma))) = (sigma^2)^N$,
$upright(bold(Sigma))^(- 1) = 1 / sigma^2 upright(bold(I))_N$, so

$ P (upright(bold(y)) divides upright(bold(X))\,upright(bold(w))) = (2 pi sigma^2)^(- N\/2) exp (- frac(1, 2 sigma^2) (upright(bold(y)) - upright(bold(X w)))^T (upright(bold(y)) - upright(bold(X w)))) $

Take log:
$log L (upright(bold(w))) = - N / 2 log (2 pi sigma^2) - frac(1, 2 sigma^2) (upright(bold(y)) - upright(bold(X w)))^T (upright(bold(y)) - upright(bold(X w)))$\(SSE
in mat)

$ (upright(bold(y)) - upright(bold(X w)))^T (upright(bold(y)) - upright(bold(X w))) = upright(bold(y))^T upright(bold(y)) - 2 upright(bold(w))^T upright(bold(X))^T upright(bold(y)) + upright(bold(w))^T upright(bold(X))^T upright(bold(X w)) $

$ log L (upright(bold(w))) = - N / 2 log (2 pi sigma^2) - frac(1, 2 sigma^2) (upright(bold(y))^T upright(bold(y)) - 2 upright(bold(w))^T upright(bold(X))^T upright(bold(y)) + upright(bold(w))^T upright(bold(X))^T upright(bold(X w))) $

$ frac(partial log L (upright(bold(w))), partial upright(bold(w))) = - frac(1, 2 sigma^2) (- 2 upright(bold(X))^T upright(bold(y)) + 2 upright(bold(X))^T upright(bold(X w))) $

Set 0 to derivative we get normal equation
$upright(bold(X))^T upright(bold(X w)) = upright(bold(X))^T upright(bold(y))$,
if $upright(bold(X))^T upright(bold(X))$ 正定then

$ hat(upright(bold(w)))_(upright("MLE")) = (upright(bold(X))^T upright(bold(X)))^(- 1) upright(bold(X))^T upright(bold(y)) $

== One-hot encoding: categorical numeric
<one-hot-encoding-categorical-numeric>
e.g. rainy (1,0,0), sunny (0,1,0) windy (0,0,1)

can introduce trouble if we add constant feature to encode bias in
feature mat: data dependencies between one-hot and bias column!
Solution: use the default schema: Set a default (0, 0,…, 0), other
features: f1 (1, 0,…,0), f2 (0, 1, …,0), e.g. rainy (0,0), sunny (1,0),
windy(0,1), so that we won't have X not full rank and thus will have
$upright(bold(X))^T upright(bold(X))$ having an invert unique solution.

Caveat: this data dependency can also be solved by regularization
($upright(bold(X))^T upright(bold(X))$ becomes
$upright(bold(X))^T upright(bold(X)) + lambda upright(bold(I))$, which
is strictly positive definite

== Regularization
<regularization>
#figure(
  align(center)[#table(
    columns: (16.48%, 16.48%),
    align: (auto,auto,),
    table.header([$ L (w) = 1 / 2 sum_(t = 1)^T (y^((t)) - hat(y)^((t)))^2 + lambda / 2 ∥w∥_2^2 + beta ∥w∥_1 $], [$ L (upright(bold(w))) = 1 / 2 ∥upright(bold(y)) - upright(bold(X w))∥_2^2 + lambda / 2 ∥upright(bold(w))∥_2^2 + beta ∥upright(bold(w))∥_1 $],),
    table.hline(),
  )]
  , kind: table
  )

Common choices

#figure(
  align(center)[#table(
    columns: (14.34%, 12.87%, 5.76%),
    align: (auto,center,auto,),
    table.header([Ridge], [LASSO], [Elastic net],),
    table.hline(),
    [$ lambda / 2 ∥upright(bold(w))∥_2^2 = lambda / 2 sum_i^d (w_i)^2 $], table.cell(align: center)[$ beta ∥upright(bold(w))∥_1 $], [Using
    both],
    [L2 norm 本来是 $sqrt(sum_i w_i^2)$，但 ridge term
    平方了一下，就没根号了], [L1 norm is just sum over $lr(|w_i|)$], [],
  )]
  , kind: table
  )

=== Why regularize: limit model complexity, trade underfit vs overfit
<why-regularize-limit-model-complexity-trade-underfit-vs-overfit>
Underfitting is often called bias: correct answer is not an option, so
we pick something that might be far from it; #strong[overfitting] shows
up as #strong[variance] of parameters $upright(bold(w))$: more choices
more variability in which one we select

$ min_(upright(bold(w))) L (upright(bold(w))) = 1 / 2 ∥upright(bold(y)) - upright(bold(X w))∥_2^2 $

$ quad upright("s.t.") quad ∥upright(bold(w))∥_2 lt.eq lambda $

Model selection = pick $lambda$

If we optimize $lambda$ and $upright(bold(w))$

together we get the L(w)

wrote above

Regularizer can limit variance in weight

Geometric understanding: ridge term is a “circle” (sphere in high D)
around origin, small $lambda$= small 圆/球半径，囊括的w choice少

// #box(image("media/image3.png", height: 0.8611111111111112in, width: 1.7498272090988627in))

=== Lasso regularization
<lasso-regularization>
并不各向同性(homogeneous in all directions) “pointy” contour are likely
being selected prefers zeroing out features when possible

Model selection of dual optimization:

Limit w within regularization region, but should be as close to minimum
in Loss as possible (here it's w2 = 0)

// == #box(image("media/image4.png", height: 0.8957534995625547in, width: 1.493274278215223in))
\ Preprocessing transform data before training into “processable” forms
\+ preserve data feature / remove data biases
<preprocessing-transform-data-before-training-into-processable-forms-preserve-data-feature-remove-data-biases>
#strong[Ordered] features (discreate): thermometer code. Use k features
for k vals, turn the first j of them to encode jth val, e.g.
(1,1,1,0,0,0)3#super[rd] in order; can also omit 1#super[st] and have
k-1 features

#strong[Linearly dependent] features: diagnosis: testing rank of X
remove / PCA; can be handle by regularization (L2: if k copies assign
1/k weight to each)

Handling #strong[feature range]: problematic for regularization (as
regularization penalizes large weight) and will make some optimizers
break (elongated contour oscillates or zigzag for SGD) transform

+ Remove “#strong[location]”: subtracting estimators of feature main
  from feature (centering), can use mean/median etc, but can only use
  train data

+ Remove “#strong[scale]”: dividing by estimate of feature scale, can be
  standard dev, max |w\_i|, interquatile range …; usually should center
  first, then scale

#figure(
  align(center)[#table(
    columns: (16.48%, 16.48%),
    align: (auto,auto,),
    table.header(table.cell(align: center)[$ x_i^((t)) = x_i^((t)) - hat(mu)_i $], [$ x_i^((t)) = x_i^((t)) dot.op 1 / hat(sigma)_i $],),
    table.hline(),
  )]
  , kind: table
  )

Handling #strong[outliers]: 1. Filter out (delete), 2. Clip (project
onto an estimate of “reasonable” range e.g. 1 elephant in mouse data use
“heaviest mouse” data for this 1 elephant outlier; 3. CDF transform
(rank transform): replace feat val by its rank in the training set, then
scale to \[0, 1\]

== Vector & Matrix derivative cheatsheet
<vector-matrix-derivative-cheatsheet>
#figure(
  align(center)[#table(
    columns: (8.29%, 12.12%, 12.58%),
    align: (auto,auto,auto,),
    table.header([Vector dot product], [Matrix vector linear
      product], [Symmetric matrix quad form],),
    table.hline(),
    [$ frac(partial (upright(bold(w))^T upright(bold(x))), partial upright(bold(w))) = upright(bold(x)) $], [$ frac(partial (upright(bold(A w))), partial upright(bold(w))) = upright(bold(A))^T $], [$ frac(partial (upright(bold(x))^T upright(bold(A x))), partial upright(bold(x))) = 2 upright(bold(A x)) $],
    [L2 norm squared], [Residual / least square quad], [Non-sym mat quad
    form],
    [$ frac(partial ∥upright(bold(w))∥_2^2, partial upright(bold(w))) = frac(partial (upright(bold(w))^T upright(bold(w))), partial upright(bold(w))) = 2 upright(bold(w)) $], [$ frac(partial, partial upright(bold(w))) ∥upright(bold(y)) - upright(bold(X w))∥_2^2 = - 2 upright(bold(X))^T (upright(bold(y)) - upright(bold(X w))) = 2 upright(bold(X))^T upright(bold(X w)) - 2 upright(bold(X))^T upright(bold(y)) $], [$ frac(partial (upright(bold(x))^T upright(bold(A x))), partial upright(bold(x))) = (upright(bold(A)) + upright(bold(A))^T) upright(bold(x)) $],
  )]
  , kind: table
  )

= Gradient descent
<gradient-descent>
Why gradient descent: O(Nk) per iter v.s. O(Nk^2) total for exact
methods

// #box(image("media/image5.png", height: 0.69375in, width: 1.694005905511811in))
// #box(image("media/image6.png", height: 0.8291666666666667in, width: 2.6088331146106736in))

== Convexity
<convexity>
a function $f : bb(R)^D arrow.r bb(R)$ is #strong[convex] if
$forall upright(bold(x))^((1)) in bb(R)^D\,upright(bold(x))^((2)) in bb(R)^D upright(" and ") 0 lt.eq c lt.eq 1$,

$ f (c upright(bold(x))^((1)) + (1 - c) upright(bold(x))^((2))) lt.eq c f (upright(bold(x))^((1))) + (1 - c) f (upright(bold(x))^((2))) $

Similar idea for sets: convex if any line b/w 2 points in the set stays
in the set

Convexity guarantees every local minimum is global minimum; strictly
convex: remove the equal in convexity unique global minimum!

=== EMA gradient descent (momentum)
<ema-gradient-descent-momentum>
Idea: try to prevent oscillation for poor conditioned (elongated/tilted
contour) by previous gradient to our gradient update
($beta$=momentum=以前grad比例)

$overline(g) = beta overline(g) + (1 - beta) g$
$theta^((i + 1)) = theta^((i)) - eta overline(g)$

== Stochastic Gradient Descent
<stochastic-gradient-descent>
Idea: if we go in the direction suggested by a single random training
example, then we on average go in the correct direction for the entire
training set

def train(X, y, steps, eta, rng):

w, b = 0.0, 0.0

for step in range(steps):

i = rng.integers(len(y))

\# uniform sample index: 0 to len(y) - 1

x\_i, y\_i = X\[i\], y\[i\]

r = x\_i \* w + b - y\_i

g = r if r \>= 0 else 2 \* r

w = w - eta \* g \* x\_i

b = b - eta \* g

return w, b

in real implementation we don't do “rng” (for uniform sampling), we
instead randomly shuffle training data and then go through all of them
each sample is called a iter, and 1 epoch is going through all data

note that for SGD we get a lot of noise near optimum

=== Minibatch SGD
<minibatch-sgd>
Idea: sample B instead of 1 sample each time, and calculate the average
of gradient over B samples reduce some noises, can be parallelized

=== Adam
<adam>
// #box(image("media/image7.png", height: 0.835764435695538in, width: 2.5034722222222223in))

= Linear Classifiers
<linear-classifiers>
$f (x) = w^top x + b\,quad hat(y) = upright(s g n) (f (x)\))$,
$hat(y) in - 1\,+ 1$, decision boundary is when $w^top x + b = 0$.
$w tack.t$ boundary, points to positive (+1) side; move b will move
boundary in parallel, scale weight(but not b): move parallel (if both no
change)

Inner product = $w^top x = sum_(i = 1)^d w_i x_i = ∥w∥ ∥x∥ cos theta$
defines vector geometry

Ortho: \$w^{\\top}x = 0⟺w\\bot x\$\; parallel \$w∥x⟺w = \\lambda x\$ (w
not 0)

Length: $∥w∥ = sqrt(w^top w) = sqrt(sum_i w_i^2)$\(L2/euc norm); normal
vec: w is the normal vec of hyperplane $w^top x + b = 0$ since it perps
all directions in this plane

训练集里的每个 #strong[example] 对 classifier 的 param 都给出一个 as
#strong[constraint]:

$y = + 1 : med w^top x + b > 0\,quad y = - 1 : med w^top x + b < 0$\;
caveat: $s = y (w^top x + b)$\;

$lr(|w^top x + b|)$ for example x, called #strong[slack] (if constraint
satisfied), #strong[violation] if not

Version space: 能把所有train examples都分对的param, 对于linear
classifier 每个example定义一个halfspace, version space is the交集(convex
set); linear dependent data: empty version space

=== Margin$w^top (x - lambda w / ∥w∥) + b upright(= 0) upright(quad) arrow.r.double upright(quad) lambda = frac(w^top x + b, ∥w∥)$
<marginwtopleftx---lambdafracwleftwrightright-bmathrm-0mathrmquad-rightarrow-mathrmquadlambda-fracwtopx-bleftwright>
Dist from example to decision boundary (i.e. move along unit vector to
w/norm(w) to bound). Note that lambda is signed. Margin of a dataset is
the smallest margin in all examples.

We want #strong[large margin] to limit \# of eligible hypotheses better
generalization

== Perceptron online / streaming learning model
<perceptron-online-streaming-learning-model>
Online model: repeat {findout x(t), predict y\_pred(t), findout y(t),
pay loss, t++}

Batch vs Online: Batch: observe all N labeled train exs, train a model,
then predict on a separate test set of N′ examples. Online: observe
input → predict → reveal label → incur loss → update.

Follow-the-leader: use a batch learner on examples seen so far to
predict the next example; Online-to-batch: run an online learner on the
training set; select a random/best/last hypothesis or combine hypotheses
by voting.

Algorithm: predict the sign of the linear score; update only on
mistakes.

Predict: $hat(y) = upright(s g n) (w^top x + b)$, update:
$w arrow.l w + y x\,quad b arrow.l b + y$

Note: since y in {+1, -1}, we are basically just add / subtracting x
from w!

Why it works: $(w + y x)^top x = w^top x + y ∥x∥^2$ $∥x∥^2$ strictly
positive, so we move the score towards the correct (y)'s direction on
every mistake update

Perception mistake bound: if
$∥x_t∥ lt.eq R\,quad frac(y_t (w^(* top) x_t), ∥w^(*)∥) gt.eq gamma > 0$
(i.e. separable with margin gamma), then perceptron makes at most
$M lt.eq (R / gamma)^2$ mistake. With cumulative normalized margin
violation L, the bound becomes 2L+(R/γ)².

= Logistic Regression
<logistic-regression>
Generative story of classification: compute P(y=1|x) as f(x), sample y
as Bernoulli(y\_pred), where y\_pred = f(x). fit a wx + b decision
boundary with generative model logistic

=== Connect log odd with probability
<connect-log-odd-with-probability>
推导: suppose prob of seeing label is p when y = 1, then
$P (Y = y divides x) = p^y (1 - p)^(1 - y)$. Take negative log:
$L = - [y log p + (1 - y) log (1 - p)]$, 合并y
:$L = - [y log p + log (1 - p) - y log (1 - p)] = - [y log frac(p, 1 - p) + log (1 - p)]$.

Define log-odds $z$\(logits) as $z = log frac(p, 1 - p)$, take
exponential on both side we can solve for p as a function of z
(sigmoid):

$ e^z = frac(p, 1 - p) arrow.r.double e^z (1 - p) = p arrow.r.double p = frac(e^z, 1 + e^z) = frac(1, 1 + upright(bold(e))^(upright(bold(- z)))) = sigma (z) $

#emph[Also:] $1 - p = frac(1, 1 + e^z) = sigma (- z)$#emph[\(1/(1 +
exp(z)))]

Plug back to loss, $L = - y z - log (1 - p) = log (1 + e^z) - y z$

So we map arbitrary real number to (0, 1) = legitimate prob, for y=0, we
want z to be as negative as possible (i.e. 1-p be as large as possible),
NLL will be log(1+exp(z)) which goes up wrt z; for y = 1,
NLL=log(1+exp(z)) -- z = log(1+exp(z)) -- log(exp(z)) = log(1/exp(z) +
1) = log(1 + exp(-z)), so it gets smaller if z increases (and that's
what we want); NLL is convex in z (good property)

== Definition
<definition>
Make log-odds z be linear in theta give x

$ z^((t)) = w dot.op x^((t)) + b arrow.r hat(y)^((t)) = sigma (w dot.op x^((t)) + b) $

NLL:
$L = sum_(t = 1)^N cal(l)_t = sum_(t = 1)^N [log (1 + e^(z_t)) - y_t z_t]\,quad z_t = w^top x_t + b$

$d log (1 + e^(z_t)) = frac(e^(z_t), 1 + e^(z_t)) thin d z_t = sigma (z_t) thin d z_t = p_t thin d z_t$=
y\_pred dz = prob of y be pos dz

$d z_t = x_t^top d w + d b$,
$d L = sum_(t = 1)^N (p_t - y_t) (x_t^top d w + d b)$

$ nabla_w L = sum_(t = 1)^N (p_t - y_t) x_t\,quad frac(partial L, partial b) = sum_(t = 1)^N (p_t - y_t) $

#strong[SGD update]:
$w_(upright(n e w)) = w - eta (hat(y) - y) x\,quad b_(upright(n e w)) = b - eta (hat(y) - y)$
($hat(y)$ is p)

Like a smoothed, probabilistic version of perceptron (if learn rate = 1,
we update with “probability” instead of the x val itself!)

=== Temperature
<temperature>
Suppose we have $sigma (beta z)$, then $1\/beta$ is called temperature.
Large $beta$ (low temp) shaper “jump” from 0 to 1 more confident in pred
(reduce random)

Caveat: $beta$ should be adjusted after training (MLE will scale w, b
according to temp if we fix a temp before training) use val set for
temperature

== Random features
<random-features>
#strong[Connect this to NN]: can also let z = nonlinear function (e.g.
$x_1^2 + x_2^2 + b$, or even a transformer); if so, it's equiv to a last
layer for NN classification; note that NLL is still convex wrt z, but
typically nonconvex in theta! (so the loss of NN is nonconvex do not
guarantee global min anymore)

More generally: sigmoid is a popular way of generating random features
to project data into new space of different (higher) dimension. E.g. for
a original feature vector $x in bb(R)^d$, one can project it to
$phi.alt in bb(R)^m$,
$phi.alt = (phi.alt_1\,phi.alt_2\,. . .\,phi.alt_m)$, each feature
$phi.alt_k$ in $phi.alt$ is generated by
$phi.alt_k = f (w_k^top x + b_k)$, where f is a nonlinear function (can
be sigmoid $sigma$), we fit new weight $u in bb(R)^m$ for $phi.alt$,
(probably) data will be separable in this new space. (choosing $w$ is
like fix(固定) the first layer weights in NN.)

== Double descent (second decrease in validation error in complex
models)
<double-descent-second-decrease-in-validation-error-in-complex-models>
Usually overfitting gets worse as $cal(H)$ gets more complex, but after
the complexity pass a threshold, overfitting gets better!! ( for the
random feature scheme, val error peaks when $m = N$\(\# feat = \#
examples in train), and then decrease (for linear regression over phi,
for logistic regression over phi it double descent happens with fewer
features and less pronounced peak val err

= Deep Neural Networks
<deep-neural-networks>
Layers of decision functions combined from blocks of
$phi.alt_k = f (w_k^top x + b_k)$ (trainable linear functions z +
nonlinear functions f)

#strong[Depth]: min \# of sequential computation steps, assuming
unlimited parallel processors. #strong[Width]: max \# of processors used
simultaneously. #strong[Work]: total number of processor-steps across
the computation.

Neural-network convention: one #strong[neuron] computes an affine func
followed by a fixed activation in one step. E.g.
$phi.alt_k = f (w_k^top x + b_k)$ is a neuron in layer $phi.alt$, and
the value of $phi.alt_k$ is called activation.

#strong[08 Multiclass and Bayes]

Bernoulli: $y in { 0\,1 }$,
$P\(y divides x\)= hat(y)^y\(1 - hat(y)\)^(1 - y)$\;
$L = -\[y log hat(y) +\(1 - y\)log\(1 - hat(y)\)\]$ (binary
cross-entropy). Categorical: one-hot $y_k$, one logit
$z_k = w_k^top x + b_k$ per class;
$hat(y)_k = exp\(z_k\)\/(sum_j exp\(z_j\))$.
$L = - sum_k y_k log hat(y)_k = - log hat(y)_(upright(t r u e))$\;
$L = log sum_k exp\(z_k\)- sum_k y_k z_k$.
$partial L\/partial z_k = hat(y)_k - y_k$. Softmax probabilities sum to
1; logits need not. Stable softmax: subtract $max_j z_j$ before exp.

Practice: two-class softmax
$hat(y)_1 = exp\(z_1\)\/(exp\(z_0\)+ exp\(z_1\)) = sigma\(z_1 - z_0\)$,
$w = w_1 - w_0$, $b = b_1 - b_0$. One sigmoid output suffices;
one-output softmax is always 1. Logistic NLL is convex in affine-model
parameters, with no general closed-form optimizer; convex does not imply
strictly convex. With separable data, unregularized MLE need not be
finite. A rare binary feature seen only in class 1 can drive its weight
$w_1 arrow.r + oo$\; regularization limits this. Softmax ignores a
common logit shift; $log\(hat(y)_k\/hat(y)_j\)= z_k - z_j$.

Bayes optimal (0--1 loss):
$upright(a r g m a x)_k P\(Y = k divides x\)= upright(a r g m a x)_k P\(x divides k\)P\(k\)$.
Naive Bayes: features conditionally independent GIVEN Y, so
$P\(x divides k\)= product_j P\(x_j divides k\)$. NB learns class
likelihoods + priors; logistic learns $P\(Y divides x\)$ directly.
Shared Gaussian class covariance gives linear log-odds; differing
covariance generally gives a quadratic boundary. Bayes optimal assumes
true probabilities; fitting NB does not guarantee optimality.

#strong[09 Network architecture and parameters]

MLP = affine layers + nonlinear activations; affine-only composition
collapses to one affine map. Depth supports compositional features and
can reduce width needed for some functions; universal approximation is
an existence result, not a training/generalization guarantee. Random
features freeze first-layer weights; ordinary MLPs train them.
Depth/width/work depend on the chosen primitive operations.

Practice: dense layer $d_(upright(i n)) arrow.r d_(upright(o u t))$ has
$d_(upright(o u t))\(d_(upright(i n)) + 1\)$ parameters incl. biases.
Total $= sum_(cal(l =) 1)^L d_(cal(l))\(d_(cal(l -) 1) + 1\)$. Neurons
are not parameters; activations add none. $9 arrow.r 7 arrow.r 2$:
$70 + 16 = 86$\; binary $9 arrow.r 7 arrow.r 1$: $70 + 8 = 78$.
$W_(cal(l)) in bb(R)^(d_(cal(l)) times d_(cal(l -) 1))$,
$b_(cal(l)) in bb(R)^(d_(cal(l)))$. Fixed weights count as stored
parameters, not trainable parameters.

Past exam: regression uses identity + MSE; binary classification sigmoid
\+ BCE; multiclass softmax + CE. CNN: local receptive fields, shared
learned filters, fewer parameters than dense layers; still needs
nonlinearities. Boolean $plus.minus 1$ inputs:
$upright(A N D) = s i g n\(X + Y - 1.5\)$,
$upright(O R) = s i g n\(X + Y + 1.5\)$, $upright(N O T) = - X$. Trace
each neuron to compose the Boolean expression.

#strong[XOR feature construction]

Original $x =\(x_1\,x_2\)$: $00\,01\,10\,11$ have labels $0\,1\,1\,0$\;
not linearly separable. Let $phi.alt_1 = sigma\(10 x_1 + 10 x_2 - 5\)$
(approx. OR), $phi.alt_2 = sigma\(10 x_1 + 10 x_2 - 15\)$ (approx. AND).
New
$phi.alt =\(phi.alt_1\,phi.alt_2\)approx\(0\,0\)\,\(1\,0\)\,\(1\,0\)\,\(1\,1\)$.
Predict 1 iff $z = phi.alt_1 - phi.alt_2 - 1\/2 > 0$. Constructed
weights, not a random-feature guarantee; dimension need not increase.

#strong[10 Forward pass and chain rule]

Forward: $h_0 = x$,
$a_(cal(l)) = W_(cal(l)) h_(cal(l -) 1) + b_(cal(l))$,
$h_(cal(l)) = f_(cal(l))\(a_(cal(l))\)$. Compute L; store activations.
Let $r_(cal(l)) = nabla_(h_(cal(l))) L$,
$delta_(cal(l)) = nabla_(a_(cal(l))) L = r_(cal(l)) dot.o f'_(cal(l))\(a_(cal(l))\)$.
Backward: $nabla_(W_(cal(l))) L = delta_(cal(l)) h_(cal(l -) 1)^top$
(outer product), $nabla_(b_(cal(l))) L = delta_(cal(l))$,
$r_(cal(l -) 1) = W_(cal(l))^top delta_(cal(l))$. Multiply derivatives
along a path; ADD contributions from different paths. Reverse order
ensures all downstream contributions to $r_(cal(l))$ are available; it
does not multiply weight gradients. Compute all gradients at the same
weights, then $theta arrow.l theta - eta nabla_theta L$.

#strong[Worked example]

No biases: $u = R e L U\(w_11 x\)$, $v = R e L U\(w_12 x\)$,
$z = w_21 u + w_22 v$, $L = 1\/2\(z - y\)^2$. Use
$(w_11\,w_12\,w_21\,w_22\)=\(2\,- 1\,1\,3)$, $x = y = 1$.

Forward: preactivations $2\,- 1$\; $u = 2\,v = 0$, $z = 2\,L = 1\/2$.
Backward: $partial L\/partial z = z - y = 1$,
$partial L\/partial u =\(z - y\)w_21 = 1$,
$partial L\/partial v =\(z - y\)w_22 = 3$. Output weights:
$partial L\/partial w_21 =\(z - y\)u = 2$,
$partial L\/partial w_22 =\(z - y\)v = 0$.

Chain rule:
$partial L\/partial w_11 = partial L\/partial z partial z\/partial u partial u\/partial w_11$
$=\(z - y\)w_21 upright(R e L U)'\(w_11 x\)x$
$= 1 dot.op 1 dot.op 1 dot.op 1 = 1$. Likewise
$partial L\/partial w_12 = 1 dot.op 3 dot.op 0 dot.op 1 = 0$.
$partial L\/partial x = 1 dot.op 1 dot.op 1 dot.op 2 + 1 dot.op 3 dot.op 0 dot.op\(- 1\)= 2$.
Gradient order $(w_11\,w_12\,w_21\,w_22)$ gives $(1\,0\,2\,0)$. Inactive
ReLU blocks the path even though $partial L\/partial v eq.not 0$.

SGD for $x = 1$, $eta = 0.1$: new weights $(1.9\,- 1\,0.8\,3)$. With
ORIGINAL weights, $x = - 1\,y = 1$ gives $u = 0\,v = 1\,z = 3\,L = 2$\;
weight gradients $(0\,- 6\,0\,2)$, $partial L\/partial x = - 6$. Active
branch switches.

Shared weights: SUM gradients from every use (e.g. CNN filter
locations). ReLU gate uses preactivation, not incoming gradient\'s sign.
Autodiff applies chain rule. Clear grads, forward, loss, backward, step;
uncleared gradients accumulate.

Output gradients: identity + half-SSE:
$partial L\/partial z = hat(y) - y$\; sigmoid + BCE:
$partial L\/partial z = hat(y) - y$ (sigmoid derivative already
included); sigmoid + half-SSE:
$partial L\/partial z =\(hat(y) - y\)hat(y)\(1 - hat(y)\)$. Softmax +
CE: vector $nabla_z L = hat(y) - y$. Average minibatch losses give
average gradients.

#strong[10 Gradient flow and optimization]

$sigma'\(z\)= sigma\(z\)\(1 - sigma\(z\)\)= 1\/4 -\(sigma\(z\)- 1\/2\)^2 lt.eq 1\/4$\;
tends to 0 as $\|z\|arrow.r oo$. $tanh'\(z\)= 1 - tanh^2\(z\)$. ReLU
derivative: 1 for $z > 0$, 0 for $z < 0$ (at 0 undefined; choose a
convention). Past exam:
$r_(cal(l -) 1) = W_(cal(l))^top d i a g\(f'_(cal(l))\)r_(cal(l))$, so
products of small factors can make early-layer gradients vanish; large
products can explode. Weight scales also matter. tanh can still
saturate; ReLU can die.

Past exam residual: $h_(upright(n e x t)) = h + F\(h\)$. Scalar:
$partial L\/partial h = partial L\/partial h_(upright(n e x t))\(1 + F'\(h\)\)$.
Vector: $nabla_h L =\(I + J_F\)^top nabla_(h_(upright(n e x t))) L$.
Identity path bypasses repeated activation derivatives; mitigates, does
not guarantee elimination of vanishing gradients. Identity skip adds no
weights; a dimension-changing projection does.

Practice nonconvexity choices: Momentum + Random restarts. Weight decay
and early stopping mainly limit overfitting. Momentum also helps
ill-conditioned convex optimization. Initialization should break neuron
symmetry; weight std typically scales as
$1\/sqrt(upright(f a n) upright("-") upright(i n))$
(activation-dependent factor). Normalize / residuals / sensible
initialization address gradient flow; clipping addresses explosion. Very
wide networks with sufficiently small updates can stay near random
features (kernel regime); feature-learning regimes change hidden
activations. Tune scaling with width, depth, optimizer.

#strong[11 Activations normalization and societal impacts]

Dead ReLU: negative preactivation on all examples gives zero local
gradient. Leaky ReLU $= m a x\(alpha z\,z\)$, $0 < alpha < 1$\; SiLU
$= z sigma\(beta z\)$\; GELU $= z Phi\(z\)$, $Phi$ = Gaussian CDF. GLU
$=\(U x + b\)dot.o sigma\(W x + c\)$: learned gate, roughly twice affine
parameters at fixed width.

Layer norm: for ONE example, $mu = 1\/d sum_j a_j$,
$s = sqrt(1\/d sum_j\(a_j - mu\)^2 + epsilon)$. Normalize
$\(a - mu\)\/s$, then learned gain g and shift b. RMS norm divides by
$sqrt(1\/d sum_j a_j^2 + epsilon)$, without centering. Batch norm: each
feature normalized ACROSS minibatch examples; inference uses stored
training statistics, not test-batch statistics. Normalization itself can
amplify gradients.

Societal: evaluate the whole deployed system and all pipeline stages,
not only model accuracy; involve affected stakeholders and monitor
subgroup harms / feedback / distribution shift. Fairness includes
allocation, process, structural constraints, participation,
representation, relationships, capabilities and redress. Unawareness
(dropping protected A) is insufficient: X can contain proxies correlated
with A.

TP/FP = predicted positive with true positive/negative; FN/TN =
predicted negative with true positive/negative.
$upright(F P R) = upright(F P)\/(upright(F P) + upright(T N))$,
$upright(F N R) = upright(F N)\/(upright(T P) + upright(F N))$,
$upright(P P V) = upright(T P)\/(upright(T P) + upright(F P))$,
$upright(N P V) = upright(T N)\/(upright(T N) + upright(F N))$. Report
subgroup rates; overall accuracy can hide class imbalance, asymmetric
costs and unequal group performance. A fair model alone does not ensure
a fair system.

#strong[Exam caveats]

Fixed features + affine logistic output: convex in output weights;
training hidden layers: generally nonconvex. Log alone does not ensure
convexity. Labels $y in { 0\,1 }$: $L = log\(1 + exp\(z\)\)- y z$\;
$t = 2 y - 1 in { - 1\,+ 1 }$: $L = log\(1 + exp\(- t z\)\)$. Double
descent is not guaranteed; $p = n$ is experiment-specific. Zero
classification error need not mean zero NLL.
