= Tensor
*Einstein summation*

#table(
  columns: (1fr, 1fr, 1fr),
  [*Einstein*], [*einsum*], [*意思*],
  [$a_i^j x_j$], [`'ij,j->i'`], [$A x$],
  [$a_i^j y^i$], [`'ij,i->j'`], [$y^top A$],
  [$A^i_(j k) B_(i l) = C_(j k l)$], [`'ijk,il->jkl'`], [沿 i contraction],
  [$a_(i j)^k b_(j k)^l c_(l m) = f_(i j m)$], [`'ijk,jkl,lm->ijm'`], [k、l 求和，j 保留],
  [$q_(b t)^d k_(b s d)$], [`'btd,bsd->bts'`], [attention scores],
)

*常见 pattern*

#table(
   columns: (1fr, 1fr, 1fr),
  [*einsum*], [*公式*], [*名字*],
  [`'ij,jk->ik'`], [$C_(i k) = sum_j A_(i j) B_(j k)$], [矩阵乘法],
  [`'ij,j->i'`], [$y_i = sum_j A_(i j) x_j$], [矩阵乘向量],
  [`'i,i->'`], [$sum_i x_i y_i$], [内积],
  [`'i,i->i'`], [$z_i = x_i y_i$], [逐元素乘],
  [`'i,j->ij'`], [$M_(i j) = x_i y_j$], [外积],
  [`'ii->'`], [$sum_i A_(i i)$], [trace],
  [`'ii->i'`], [$A_(i i)$], [对角线],
  [`'ij->ji'`], [$A_(j i)$], [转置],
  [`'ij->i'`], [$sum_j A_(i j)$], [每行求和],
  [`'bij,bjk->bik'`], [], [batch matmul],
  [`'bld,dk->blk'`], [], [`nn.Linear`],
  [`'bqd,bkd->bqk'`], [$Q K^top$], [attention scores],
  [`'bqk,bkd->bqd'`], [], [`weights @ v`],
)

- *Signal & Sampling*: cont' signal = cont'$f$ w.r.t time ($f(t)$) or space $f(x,y)$. *Sampling* at regular interval: 1D (audio) $arrow.r$ *vector*, 2D (grayscale img) $arrow.r$ *matrix*, higher-D/multi-channel (RGB img, video) $arrow.r$ *tensor*.

= Convolution Neural Network (CNN)

*Properties of convolution layers*: (1): translation (平移) *equivariance*: $f("shift"(x)) = "shift"(f(x))$ (*invariance* via *pooling*); (2) parsimonious (few parameters); (3) faster (sparse, fft)

== Output shape formula

$ N_"out" = floor((N+ 2P - D(K-1) - 1)/ S) + 1 $
- $P$ (padding); _valid_(no padding), zero, cyclic (repeat whole segment), reflect (flipped), hold (repeat closest to boundary); $S$ (stride); $D$(dilution): "sample" every $D$ elem (⏫receptive field w/o ⏫ param); $K$: conv. kernel size
- $k_("eff")$: effective coverage = $d(k-1) + 1$
- *\# Params*: *Conv2d*: $(K_h K_w C_"in" + 1) C_"out"$ ($C$: channel); *1x1 Conv*: $(C_"in" + 1) C_"out"$; *FC*: $(D_"in" + 1) D_"out"$; *Pool/ReLU*: $0$. _(drop $+1$ if no bias)_
- *Shape control*: *Pooling* (max/avg, local invariance); *vec/unvec* (flatten/reshape); *1x1 Conv* (change $C$, mix channels w/o changing $H, W$); *multi-head* (parallel branches).
- *Filters*: linear conv $arrow.r$ blur (low-pass), sharpen, edge (high-pass), band-pass; + *nonlinearity* (ReLU) $arrow.r$ corners, shapes.
