= Tensor
*Einstein summation*: *(1)* $a_i^j x_j$: `'ij,j->i'` ($A x$, $sum_j A_(i j) x_j$); *(2)* $a_i^j y^i$: `'ij,i->j'` ($y^top A$); *(3)* $A^i_(j k) B_(i l) = C_(j k l)$: `'ijk,il->jkl'` (沿 $i$ contraction); *(4)* $a_(i j)^k b_(j k)^l c_(l m) = f_(i j m)$: `'ijk,jkl,lm->ijm'` ($k,l$ 求和, $j$ 保留); *(5)* $q_(b t)^d k_(b s d)$: `'btd,bsd->bts'` (attention scores).\
*`einsum` patterns*: *(1)* `'ij,jk->ik'` matmul $sum_j A_(i j) B_(j k)$; *(2)* `'bij,bjk->bik'` batch matmul; *(3)* `'i,i->'` inner $sum_i x_i y_i$; *(4)* `'i,i->i'` elem $x_i y_i$; *(5)* `'i,j->ij'` outer $x_i y_j$; *(6)* `'ii->'` trace $sum_i A_(i i)$; *(7)* `'ii->i'` diag $A_(i i)$; *(8)* `'ij->ji'` transpose $A_(j i)$; *(9)* `'ij->i'` row sum $sum_j A_(i j)$; *(10)* `'bld,dk->blk'` `nn.Linear`; *(11)* `'bqd,bkd->bqk'` attn $Q K^top$; *(12)* `'bqk,bkd->bqd'` `weights @ v`.
- *Signal & Sampling*: cont' signal = cont' $f$ w.r.t time ($f(t)$) or space $f(x,y)$. *Sampling* at regular interval: 1D (audio) $arrow.r$ *vector*, 2D (grayscale img) $arrow.r$ *matrix*, higher-D/multi-channel (RGB img, video) $arrow.r$ *tensor*.

= Convolution Neural Network (CNN)
*Properties of convolution layers*: (1) translation (平移) *equivariance*: $f("shift"(x)) = "shift"(f(x))$ (*invariance* via *pooling*); (2) parsimonious (few parameters); (3) faster (sparse, fft)
== Output shape formula
$ N_"out" = floor((N+ 2P - D(K-1) - 1)/ S) + 1 $
- $L = N + "padding"$; $k_("eff") = D(k-1) + 1$, out = $floor((L - k_("eff"))\/S) + 1$
- $P$ (padding); _valid_ (no padding), zero, cyclic (repeat whole segment), reflect (flipped), hold (repeat closest to boundary); $S$ (stride); $D$ (dilation): "sample" every $D$ elem (⏫receptive field w/o ⏫ param); $K$: conv. kernel size
- $k_("eff")$: effective coverage = $d(k-1) + 1$
- *【\# Params】*: *Conv2d*: $(K_h K_w C_"in" + 1) C_"out"$ ($C$: channel); *1x1 Conv*: $(C_"in" + 1) C_"out"$; *Depthwise*: $(K_h K_w + 1) C_"in"$; *FC*: $(D_"in" + 1) D_"out"$; *Pool/ReLU*: $0$. _(drop $+1$ if no bias)_
- *Shape control*: *Pooling* (max/avg, local invariance); *vec/unvec* (flatten/reshape); *1x1 Conv* (change $C$, mix channels w/o changing $H, W$); *multi-head* (parallel branches).
- *Filters*: linear conv $arrow.r$ blur (low-pass), sharpen, edge (high-pass), band-pass; + *nonlinearity* (ReLU) $arrow.r$ corners, shapes.

== CNN Proofs & Contraction
*Translation Equivariance (Proof)*: Shift $(S_Delta x)[t] = x[t-Delta]$, 1D conv $(w * x)[t] = sum_k w[k] x[t-k]$. *(1)* LHS: $(w * S_Delta x)[t] = sum_k w[k] x[t-Delta-k]$. *(2)* RHS: $(S_Delta (w * x))[t] = (w * x)[t-Delta] = sum_k w[k] x[t-Delta-k] = "LHS"$ (equivariant). *Breaks*: stride $S>1$ (only multiples of $S$), zero padding (boundary), FC layer. *Global avg/max pool*: shift only permutes ${z[t]} arrow$ *translation invariant* ($f(S_Delta x) = f(x)$).\
*Conv = Toeplitz Matrix*: 1D conv $y = W x$ has $W_(i,j) = w_(i-j)$ (constant diagonals = weight sharing; zeros outside kernel = locality/sparsity).\
*Stacked Linear Conv & Receptive Field (RF)*: Two linear $3 times 3$ convs (no activation) $= 1$ linear $5 times 5$ conv (associativity) — need ReLU for expressivity; stacking saves params ($2 dot 9 C^2 = 18 C^2 < 25 C^2$). $L$ layers stride-1 $3 times 3$ $arrow "RF" = 1 + 2L$; general $"RF"_ell = "RF"_(ell-1) + (K_ell - 1) product_(m < ell) S_m$.\
*Multi-channel Contraction*: 2D conv contracts $C_"in", k_h, k_w$ (`'bchw,oihw->bo...'`); 1x1 conv contracts $C_"in"$ at each $(h,w)$ (`'bchw,oc->bohw'`).\
*Handcrafted 1D Conv*: Exact `"111"` in 0/1 seq $arrow w=[-1,1,1,1,-1]$, bias $-2.5$, thresh $>0$ (`0` both sides). Pattern `[+1,-1]` $arrow w=[1,-1]$ (xcorr) or $[-1,1]$ (conv).
