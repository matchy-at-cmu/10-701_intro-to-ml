= Recurrent Neural Network
#let Whh = $W_(h h)$
#let Whx = $W_(h x)$
#let Why = $W_(h y)$
#let hp = $circle.small$

- *idea*: hidden state at each step becomes another input to the next step
- *Elman network*
$
z_t = #Whx x_t + #Whh h_(t-1) quad, h_t = f(z_t),\
o_t = #Why h_t, quad hat(y)_t = op("softmax")(o_t)
$

$x_t in RR^(d_x)$, $h_t in RR^(d_h)$, $o_t in RR^(d_y)$ \
$=>$ shape = (out, in): #Whx $d_h times d_x$, #Whh $d_h times d_h$, #Why $d_y times d_h$.

// == Task types
// - *Many-to-one* (sentiment): after the sentence feed a special token `***`; read output and loss only there.
// - *Many-to-many, matched* / transduction (POS, OCR): read every step.
// - *Generation* (translation, LM): read prompt, `***`, then each step sample a token and feed it back as next input; stop at `***`.

// == Block (HW4 notation)
// - Same weights every step $=>$ \#params independent of $T$. Unrolled = deep net, depth $= T$.
// - No fixed context window (any length), but the whole past is squeezed into fixed-size $h_t$ $=>$ distant info lost. Transformer: window = max $L$, cost $O(L^2)$, params also independent of $L$.

// == PyTorch (HW4 `rnn.py`)
// ```python
// embedded = self.embedding(text)            # (B, L, d_in)
// hidden = torch.zeros(text.shape[0], d_h)   # (B, d_h)
// for step in embedded.unbind(dim=1):        # L tensors (B, d_in)
//     hidden = torch.tanh(self.layer_norm(
//         self.input_to_hidden(step)
//         + self.hidden_to_hidden(hidden)))  # (B, d_h)
//     outputs.append(self.hidden_to_output(hidden))  # (B, C)
// out = torch.stack(outputs, dim=1)          # (B, L, C)
// pred = out[:, -1, :].argmax(dim=1)         # (B,) read last step
// ```
// `unbind(dim=k)` removes dim $k$ into a list; `stack(list, dim=k)` inserts a new dim $k$; `cat` lengthens an existing dim; `Linear(a, b)` replaces last dim $a -> b$.

// Train loop: `zero_grad()` → `pred = model(x)` → `loss = criterion(pred, y)` → `loss.backward()` → `optimizer.step()`. Optimizer: `optim.Adam(model.parameters(), lr=...)`.

== BPTT
$G_v = (partial J)/(partial v)$, same shape as $v$. Forward multiply by $W$, backward by $W^top$.
$ G_(h_t) = #Why^top G_(o_t) + #Whh^top G_(z_(t+1)) quad (G_(z_(T+1)) = 0) $
$ G_(z_t) = G_(h_t) #hp f'(z_t) $
$f = tanh$: $f' = 1 - h_t #hp h_t$. $f = sigma$: $f' = h_t #hp (1 - h_t)$. Linear: $G_(z_t) = G_(h_t)$. Elementwise $f$ only ($#hp$); softmax, LayerNorm, gating are not elementwise.
$ (partial J)/(partial #Why) = sum_t G_(o_t) h_t^top, quad (partial J)/(partial #Whh) = sum_t G_(z_t) h_(t-1)^top, quad (partial J)/(partial #Whx) = sum_t G_(z_t) x_t^top $
// Same param used every step $=>$ sum over $t$. $G$ on the left, transposed input on the right; outer product $(d_"out", 1)(1, d_"in")$ = shape of $W$. Softmax + CE: $G_(o_t) = hat(y)_t - y_t$.

*Loss only at last step* ($T = 3$): $G_(o_1) = G_(o_2) = 0$.
$ G_(h_1) = #Whh^top ((#Whh^top ((#Why^top G_(o_3)) #hp f'(z_3))) #hp f'(z_2)) $
Linear: $(partial J)/(partial h_t) = (#Whh^top)^(T - t) #Why^top G_(o_T)$. Note $(#Whh^top)^2 = (#Whh^2)^top eq.not #Whh^2$.
$ (partial J)/(partial #Whh) = G_(z_3) h_2^top + G_(z_2) h_1^top + G_(z_1) h_0^top $
(drop last term if $h_0 = 0$). Each step back multiplies another $#Whh^top$ and $f'$ $=>$ vanishing / exploding gradients.

== Gating (long-term memory)
$ z_(t+1) = g_t #hp z_t + (1 - g_t) #hp hat(z)_t, quad g_t = sigma(dots) in (0, 1) $
$g approx 1$: keep old value, gradient passes back unchanged; $g approx 0$: write candidate $hat(z)_t$. Differentiable, trained. MGU, GRU, LSTM. Residual = fixed ungated shortcut (fixes depth in transformers); gating = learned (fixes time in RNNs).

// == RNN language model
// *Train*: next-token prediction, cross-entropy summed over steps, any unlabeled text.
// *Predict*: read prompt; each step softmax over vocab (a 50k-sided weighted die), sample, copy the sample back as next input (condition on it); stop at `***`.
// $ P(w_1 w_2 w_3 | "p") = P(w_1 | "p") P(w_2 | "p", w_1) P(w_3 | "p", w_1, w_2) $
// *Temperature*: $P(k) = exp(s_k \/ T) \/ sum_j exp(s_j \/ T)$. $T -> 0$: greedy (falls into loops); $T$ large: near uniform.
