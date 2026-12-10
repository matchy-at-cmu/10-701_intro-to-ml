= Embedding
- *motivation*: need to handle variable length input #sym.arrow discrete tokens, use tokens combination #sym.arrow map 1 token to vector $in bb(R)^d, d << |"vocab"|$
- *how*: linear map $bb(R)^("vocab size") arrow bb(R)^("embedding size")$
// == Proxy (surrogate) task
// Not the task we care about, but related to the true task, with plentiful, cheap, unlabeled data. Gives the true task a better inductive bias.
// - *Next-token prediction*: predict next word from previous ones (GPT).
// - *Masked token prediction*: hide a word, guess it from both sides (Word2Vec).
// - *Autoencoder*: reconstruct $x$ through a bottleneck.

// == Multi-task vs. pre-train / fine-tune
// *Multi-task*: shared trunk, one head per task,
// $ J = J_"true" + lambda J_"proxy", quad lambda "small" $
// (+) regularizes, no forgetting. (−) proxy is expensive and must be retrained with each true task.

// *Pre-train* on proxy, then *fine-tune* on true task with a new head. Pre-training = a much better init; SGD moves params a little, so it is not erased at once. (+) train once, fine-tune many tasks. (−) *forgetting*. Fixes: lr $>= 10 times$ smaller + early stopping; or freeze weights, learn a regularized offset (weight decay, or low rank = *LoRA*). Cheapest: freeze all, train a linear classifier on hidden states (usually worse than full fine-tune).

// == Autoencoder models
// *Linear AE*: $u = V x$, $hat(x) = W u$,
// $ min_(V, W) sum_i norm(W V x^((i)) - x^((i)))^2 $
// Closely related to *PCA*: basis points along max spread. Ambiguous, fix with $V = W^top$.

// *Bag of words*: $x = sum$ one-hots, so $u = sum$ embeddings. Sum ignores order: keeps which words and counts only.

// *LSA*: linear AE on BoW; drop stopwords, IDF-weight rare words, no mean-centering.

// *Word2Vec*: masked token prediction, encoder and decoder share $V$. $z = sum_("context" c) v_c$,
// $ P(y | "ctx") = exp(z dot v_y) / (sum_(y') exp(z dot v_(y'))) $
// SGD pulls context words and answer together, pushes all others apart. Softmax over dot products = same search as attention.
