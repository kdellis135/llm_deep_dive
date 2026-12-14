*[AUC]: Area under the ROC curve: the chance a random positive example scores higher than a random negative one
*[BM25]: Best Matching 25: a classic keyword-ranking formula used in search engines
*[BPE]: Byte-pair encoding: a tokenizer that repeatedly merges the most frequent pair of symbols
*[CNN]: Convolutional neural network
*[CoT]: Chain of thought: the model writes out intermediate reasoning before answering
*[DPO]: Direct preference optimization: learns from preference pairs without a separate reward model
*[FLOPs]: Floating-point operations (a count of arithmetic, not a speed)
*[FSDP]: Fully sharded data parallel: splits parameters, gradients and optimizer state across GPUs
*[GELU]: Gaussian error linear unit: a smooth version of ReLU used in GPT-2 and BERT
*[GQA]: Grouped-query attention: several query heads share one key/value head to shrink the KV cache
*[GRPO]: Group relative policy optimization: RL that scores each sample against others for the same prompt
*[HNSW]: Hierarchical navigable small world: a graph index for fast approximate nearest-neighbour search
*[ICL]: In-context learning: learning a task from examples in the prompt, without changing weights
*[KL]: Kullback–Leibler divergence: how much extra surprise you pay using one distribution in place of another
*[LoRA]: Low-rank adaptation: fine-tunes a model by learning small low-rank updates to its weight matrices
*[LSTM]: Long short-term memory: a recurrent network with gates that help it remember over long sequences
*[MAE]: Mean absolute error
*[MHA]: Multi-head attention
*[MLA]: Multi-head latent attention: compresses keys and values into a small latent vector (DeepSeek)
*[MLE]: Maximum likelihood estimation: choose the parameters that make the observed data most probable
*[MLP]: Multilayer perceptron: layers of weighted sums followed by nonlinear activations
*[MoE]: Mixture of experts: each token is routed to a few of many feed-forward "expert" networks
*[MQA]: Multi-query attention: all query heads share a single key/value head
*[MSE]: Mean squared error: the average of the squared differences between predictions and targets
*[NLL]: Negative log-likelihood: −log of the probability the model gave to what actually happened
*[PCA]: Principal component analysis: finds the directions along which data varies most
*[PPO]: Proximal policy optimization: a reinforcement-learning algorithm that limits how far each update moves the policy
*[QLoRA]: LoRA applied on top of a model quantized to 4 bits
*[RAG]: Retrieval-augmented generation: fetch relevant documents and put them in the prompt
*[ReLU]: Rectified linear unit: max(0, x)
*[RLHF]: Reinforcement learning from human feedback
*[RLVR]: Reinforcement learning with verifiable rewards (e.g. checking a math answer or running tests)
*[RMSE]: Root mean squared error
*[RMSNorm]: Root-mean-square normalization: LayerNorm without subtracting the mean
*[RNN]: Recurrent neural network: processes a sequence one step at a time, carrying a hidden state
*[ROC]: Receiver operating characteristic: true-positive rate vs false-positive rate as the threshold varies
*[RoPE]: Rotary position embedding: encodes position by rotating query and key vectors
*[RRF]: Reciprocal rank fusion: combines several rankings by summing 1/(k + rank)
*[SAE]: Sparse autoencoder: learns a sparse, more interpretable basis for a model's activations
*[SFT]: Supervised fine-tuning: training on example prompts with ideal responses
*[SGD]: Stochastic gradient descent: gradient descent using a small random batch of examples per step
*[SiLU]: Sigmoid linear unit, x·σ(x), also called Swish
*[SVD]: Singular value decomposition: writes any matrix as rotation × stretch × rotation
*[SwiGLU]: A gated feed-forward layer using SiLU, used in Llama-style models
*[TTFT]: Time to first token
*[ZeRO]: Zero redundancy optimizer: shards optimizer state, gradients and parameters across GPUs
