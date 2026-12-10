= Transformer
*Attention* = soft lookup of queries in a database of (key, value) pairs. Weights $p_(i j) = "softmax"_j (q_i dot k_j \/ sqrt(d_k))$, output $o_i = sum_j p_(i j) v_j$.
$ "Attn"(Q,K,V) = "softmax"((Q K^T)/sqrt(d_k) + M) V $
$Q in RR^(T times d_k)$, $K in RR^(S times d_k)$, $V in RR^(S times d_v)$. \
Score matrix $T times S$, softmax over each *row*. \
$sqrt(d_k)$ does not change expressive power, only makes init less sensitive to $d_k$. $q, k$ must share dim; $v$ may differ.\
*Self-attention:* $q_i = Q x_i$, $k_i = K x_i$, $v_i = V x_i$ from the same sequence (pronoun $->$ referent, apple $->$ grocery). \  Cross-attention: $Q$ from decoder, $K, V$ from encoder.\
*Cost:* time $O(T^2 d)$, memory $O(T^2)$; fully parallel over positions (vs RNN sequential).\
*Causal mask* $M_(i j) = -infinity$ for $j > i$: needed for next-token prediction / generation; not for classification or tagging (bidirectional OK). Sparse attention: attend to a subset (own + earlier, local window).\
*Multi-head:* $h$ heads in parallel, each $d\/h$ wide, concat, $W^O$ back to $d_"model"$ (residual needs same width). *GQA:* several query heads share one $K, V$ head $->$ less memory (KV cache).\
*Params/block* (no bias): attn $4 d^2$ ($W^Q, W^K, W^V, W^O$; same for any \#heads); MLP $2 d d_"ff"$ ($= 8d^2$ if $d_"ff"=4d$); SwiGLU MLP has 3 matrices.\
*Position.* Without it attention is permutation *equivariant* in queries and *invariant* to DB order. Fixes: add sin/cos (or learned) embeddings at the input, or *RoPE*: split $q, k$ into 2-D blocks, rotate block $b$ by $theta_b dot "pos"$; $(R_(j theta) k) dot (R_(i theta) q) = (R_((j-i) theta) k) dot q$ $->$ score depends only on offset $Delta = j - i$: a sum of sinusoids in $Delta$ with amplitude $norm(q) norm(k)$, phase = angle between them. $V$ not rotated. Frequencies on a geometric grid ($theta_b = B^(b\/N)$) $->$ scale-invariant accuracy (any $f(Delta)$ up to the Fourier basis).\
*Block (Llama 3, pre-norm):* $x <- x + "Attn"("Norm"(x))$, $x <- x + "MLP"("Norm"(x))$; RMSNorm, GQA, RoPE, SwiGLU. Original transformer = post-norm. MLP acts per token (no mixing between positions).\
*Uses:* transduction (one output per input); generation = mask + shift, append output; many$:$1 classification: add special token at start/end, read its output. Encoder (no mask) – decoder (causal + cross-attn); decoder-only (GPT/Llama) most common now.\
*MoE:* router sends each token to top-$k$ experts $->$ many params, same compute/token. *Linear attention:* $O(T)$, fixed-size lossy memory (like RNN); often mixed with some full-attention layers.\
*Why popular:* flexible (variable length, multimodal = sequence of embeddings, RAG), long context without forgetting (vs RNN compressing into fixed $h$), massively parallel training, predictable scaling (tune on small models).\
