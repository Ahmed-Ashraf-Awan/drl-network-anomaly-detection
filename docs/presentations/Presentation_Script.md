# Presentation Script
## Network Abnormal Traffic Detection via Deep Reinforcement Learning
### Ahmed Awan — Internship Presentation, June 2026

---

> **How to use this script:**
> Read it before the presentation, not during. The goal is to internalise the flow so you can speak naturally. Each section has the key points — say them in your own words, don't memorise verbatim. Estimated time per slide is in brackets.

---

## SLIDE 1 — Title  [~30 seconds]

*"Good morning / afternoon. I'm going to walk you through my understanding of this paper — Network Abnormal Traffic Detection Framework Based on Deep Reinforcement Learning, published in IEEE Wireless Communications in June 2024 by Dong, Xia, and Wang — and then lay out my plan for reimplementing it.*

*The presentation has two parts: first, making sure I understand the paper end to end, and second, a concrete plan for how I intend to reproduce the results."*

---

## SLIDE 2 — The Problem  [~90 seconds]

*"Before getting into the paper's solution, it's worth being precise about what problem it's actually solving — because there are three distinct problems, not one.*

*The first is high dimensionality. Each network connection produces over a hundred measurable features — things like how long the connection lasted, how many bytes were transferred, what protocol was used. Not all of these are useful, and some actively interfere with each other. Feeding everything into a model without selecting the right features is wasteful and hurts accuracy.*

*The second is class imbalance. In the benchmark dataset, normal traffic makes up 53% of samples, while the rarest attack type accounts for just 0.04%. A model that simply labels everything as normal would be correct 53% of the time — but completely useless. The challenge is forcing the model to learn the minority attack patterns it will almost never see during training.*

*The third, and arguably the hardest, is unknown attacks. Attackers constantly evolve their methods. A model trained only on known attack variants needs to generalise to variants it has never seen. This is the problem that separates truly robust intrusion detection from systems that just memorise their training data.*

*Traditional machine learning — Naive Bayes, SVM, even standard deep learning — struggles with at least one of these three. This paper addresses all three simultaneously."*

---

## SLIDE 3 — Framework Overview  [~60 seconds]

*"The paper's answer is a four-stage framework. I'll cover each stage in detail, but it's useful to see the full picture first.*

*Stage one is data collection — three public benchmark datasets are used. Stage two is pre-processing — cleaning and standardising the raw data so a model can actually work with it. Stage three is feature selection — using an optimisation algorithm called HGSO, which stands for Henry Gas Solubility Optimisation, to identify the most informative features and discard the rest. And stage four is the detection model itself — A3CAD, which stands for Asynchronous Advantage Actor-Critic Abnormal Detection, a deep reinforcement learning model running across 12 parallel agents.*

*Each stage is specifically designed to address one of the three problems I just described."*

---

## SLIDE 4 — Data Collection  [~75 seconds]

*"Three datasets are used. I want to highlight why three, not one.*

*NSL-KDD is the oldest — based on a 1998 simulation — but it's the most demanding benchmark because its test set contains 17 attack subtypes the model never sees during training. That directly tests the model's ability to generalise to unknown attacks.*

*UNSW-NB15 is more modern, from 2015, with over two and a half million samples and nine attack categories. It has no unknown attacks, so it serves as a cleaner benchmark where we'd expect higher scores.*

*AWID is also from 2015, but it's unique because it was captured in a real WiFi environment, not a simulation. It's the most practically relevant for wireless network security.*

*Using three datasets instead of one is a deliberate credibility choice — it shows the framework isn't just tuned for one specific benchmark."*

---

## SLIDE 5 — Pre-processing  [~75 seconds]

*"Raw network data can't go directly into a model. A neural network is purely mathematical — it operates on numbers. So any text, missing values, or features on wildly different scales need to be handled first.*

*Three operations are applied. Max-min normalisation scales all continuous features to a range between zero and one. This prevents a feature like bytes transferred — which can reach millions — from drowning out a feature like connection duration, which might only vary between zero and one hundred. Without normalisation, the model would effectively treat byte count as the only thing that matters.*

*One-hot encoding converts categorical text features into binary columns. The protocol field, for example, has three values — TCP, UDP, ICMP. You can't feed the word 'TCP' into a neural network, so you replace that one column with three binary columns, one per option. This is why NSL-KDD expands from 41 original features to 122 after pre-processing.*

*Data cleaning removes columns that add no information — constant-value columns, columns with too many missing values, network address columns that are unique per connection and therefore unlearnable."*

---

## SLIDE 6 — Feature Selection  [~75 seconds]

*"After pre-processing, NSL-KDD has 122 features. Not all of them contribute equally. Some are correlated with each other — meaning they carry the same information twice. Some add noise. High dimensionality also increases training time and memory cost.*

*Feature selection finds the optimal subset. The paper uses HGSO — Henry Gas Solubility Optimisation — which is a metaheuristic algorithm inspired by Henry's Law of gas solubility in physics. It maintains a population of candidate feature subsets, evaluates each one using a fast K-Nearest Neighbours classifier, and evolves toward the best combination over many iterations.*

*The reason HGSO is used instead of gradient-based methods is that feature selection is a binary decision — each feature is either in or out. There's no derivative to compute for a binary choice. Metaheuristics are the right tool here.*

*The results: NSL-KDD goes from 122 features down to 91. The direct impact on accuracy is measurable — A3CAD with HGSO scores 84.13% versus 82.00% without it. That 2.13% difference comes purely from selecting the right features."*

---

## SLIDE 7 — A3CAD Model  [~90 seconds]

*"This is the core of the paper. A3CAD is a deep reinforcement learning model. Let me break down what that means.*

*It has two neural networks working together. The Actor network is the decision maker — given 91 feature values describing a network connection, it outputs a probability distribution over five classes: Normal, DoS which is Denial of Service, Probe, R2L which is Remote to Local, and U2R which is User to Root. It then selects the most likely label.*

*The Critic network is the evaluator. It doesn't classify anything — it looks at the same input and asks a different question: how good is this situation overall? How much reward should I expect from here? It outputs a single number called the state value.*

*These two networks improve each other through a quantity called the advantage value — the difference between what actually happened and what the critic expected. If the model correctly classified a pattern the critic thought would be confusing, that's a large positive advantage — and the actor's weights are updated to make that choice more likely in the future.*

*The multi-agent setup on the right means 12 of these actor-critic pairs run in parallel, each on its own CPU thread. They all share one global network — pushing their learned gradients up and pulling down the latest weights. This is why no GPU is needed — the parallelism is achieved through CPU threads, not GPU cores."*

---

## SLIDE 8 — A3CAD Innovations  [~90 seconds]

*"The paper doesn't just use standard A3C — Asynchronous Advantage Actor-Critic. It makes three specific improvements that are directly motivated by the intrusion detection problem.*

*The first is the entropy exploration term in the actor loss function. Standard A3C tends to become overconfident quickly — it starts assigning near-100% probability to one class and stops exploring. For known attacks this is fine, but for unknown attack variants the model has never seen, overconfidence leads to wrong classifications it refuses to reconsider. The entropy term mathematically penalises overconfidence — it rewards the model for staying somewhat uncertain, which keeps it open to classifying novel patterns correctly.*

*The second is the log-steps term in the critic loss. Early in training, the critic's estimates are noisy and unreliable — large updates based on unreliable estimates causes instability. The log of steps taken so far grows slowly at first and faster later, meaning the model automatically transitions from cautious early updates to more aggressive later updates. No manual tuning required.*

*The third is the Deep Maxout Neural Network architecture. Standard ReLU neurons can permanently stop learning — a problem called dying ReLU. Maxout neurons run two competing weighted sums and take the larger one, which means they almost never die. Combined with dropout in the deeper layers to prevent overfitting, this gives more robust generalisation to unseen attack variants."*

---

## SLIDE 9 — Results  [~90 seconds]

*"The bar chart on the left shows F1-score comparisons on NSL-KDD — the hardest dataset. F1-score is a combined measure of precision and recall, which penalises models that achieve good accuracy by sacrificing one for the other.*

*Reading left to right: DQL — Deep Q-Learning — is the weakest at 75.28%, primarily because it was designed for game-playing environments and overestimates Q-values in the presence of class imbalance. DRL-IDS improves to 75.43% by adding feature selection but uses a slower algorithm. IA3C — Improved A3C — reaches 80.09% with a more complex CNN plus attention architecture. A3CAD without feature selection hits 82.00% — proving the algorithmic innovations in A3CAD alone outperform IA3C. The full framework with HGSO reaches 84.00%.*

*Each step of the pipeline contributes a measurable improvement. This is important — the paper isn't just claiming the final number is good, it's showing you where the improvement comes from.*

*On the right, the accuracy across all three datasets. AWID scores 99.21%, UNSW-NB15 92.51%, NSL-KDD 84.13%. The decrease is proportional to difficulty — AWID has only 3 attack types and no unknowns in training, NSL-KDD has 17 unknown attack subtypes. This gradient of results is actually a sign the model is behaving sensibly, not overfitting to a single benchmark.*

*One more point: A3CAD achieves these scores while being faster than IA3C in both training and test time. Accuracy and speed are not traded off here."*

---

## SLIDE 10 — Limitations  [~60 seconds]

*"The paper is honest about what doesn't work well, and I think it's important to acknowledge these rather than gloss over them.*

*R2L and U2R — Remote to Local and User to Root — are detected poorly. The confusion matrix in the paper shows this clearly. U2R accounts for 0.04% of the dataset. Even with 12 agents sampling in parallel, the model rarely encounters enough U2R examples to learn its patterns. This is a real concern because U2R, which means a user escalating their privileges to root level, is one of the most dangerous attack types in practice.*

*The datasets are also showing their age — NSL-KDD is based on a 1998 simulation. Encrypted traffic, IoT devices, and modern protocols are absent.*

*Finally, in A3CAD the next state is read from a fixed dataset rather than generated by interaction with a live network. This limits the reinforcement learning aspect — the model never truly explores a dynamic environment. The authors explicitly flag this as future work."*

---

## SLIDE 11 — Reimplementation Plan  [~90 seconds]

*"The internship is two months, so I've laid out a six-phase plan across eight weeks. Week one — this week — was familiarisation with the paper, which is essentially what this presentation represents.*

*Phase two in week two is environment setup — getting the Python stack running, downloading all three datasets, and reading the two key referenced papers: the original A3C paper by Mnih et al. from 2016, and the HGSO paper by Neggaz et al. from 2020, since I'll need to implement both algorithms from scratch.*

*Phase three covers weeks three and four — the pre-processing pipeline. This has clear validation checkpoints: NSL-KDD should produce exactly 122 features after encoding, UNSW-NB15 should produce 204, and AWID should produce 49. If those numbers don't match, something is wrong and I can catch it early.*

*Phase four is the critical path — HGSO feature selection, spanning weeks four to six. I've allocated two full weeks because implementing a metaheuristic optimisation algorithm from scratch, with no reference code, is genuinely uncertain. The validation checkpoints are the feature counts: 91 for NSL-KDD, 164 for UNSW-NB15, 29 for AWID.*

*Phase five is the A3CAD model itself — weeks six and seven. This means building the DMNN architecture, the Actor-Critic agents, implementing the entropy and log-steps modifications that are the paper's specific contributions, and setting up the twelve-thread asynchronous loop.*

*Phase six in week eight is evaluation — training on all three datasets and attempting to reproduce Tables 1, 2, and 3 from the paper, including training and test time comparisons.*

*The critical path is phase four. If HGSO implementation takes longer than expected, it delays everything downstream. I'll flag that immediately if it becomes a risk."*

---

## SLIDE 12 — Resources Required  [~60 seconds]

*"For hardware, the paper uses an Intel i7-8700 — a six-core, twelve-thread processor — with 16 gigabytes of RAM. The agent count in A3CAD equals the thread count, so the CPU specification is a hard constraint, not just a recommendation. No GPU is needed — this is a stated advantage of the design.*

*For software, Python is the primary language with MATLAB used for visualisations. The deep learning framework isn't stated in the paper — I'll confirm whether the authors used TensorFlow or PyTorch and match that. Standard scientific libraries — NumPy, Pandas, scikit-learn — are sufficient for pre-processing and HGSO.*

*The three datasets are all publicly available and free. AWID requires registration with the University of Aegean but is otherwise open access.*

*The key risk I want to flag: the authors did not publish any source code alongside this paper. HGSO and the A3CAD modifications will both require reimplementation from the paper description alone. This introduces uncertainty in phase three and four timelines."*

---

## SLIDE 13 — Summary  [~45 seconds]

*"To summarise: the paper proposes a four-stage framework that addresses high dimensionality through HGSO feature selection, class imbalance and unknown attacks through A3CAD's multi-agent reinforcement learning with exploration incentives.*

*The key results are 84.13% F1 on the hardest benchmark and 99.21% on the WiFi dataset, outperforming all comparison models on all four metrics while being faster than the nearest competitor.*

*The honest limitation is weak detection of minority attack classes, which remains an open problem.*

*My reimplementation plan is five phases over six weeks, with the critical challenge being the HGSO and A3CAD implementations that need to be built from scratch.*

*I'm happy to take any questions."*

---

## Likely Questions and How to Answer Them

**Q: Why reinforcement learning instead of just supervised learning? You have labelled data.**

*"Good question. The labels do inform the reward signal — a correct classification gives reward 1, incorrect gives 0. But the RL mechanism adds two things supervised learning can't: first, the advantage value gives a richer training signal than simple right/wrong — it tells the model whether it was right in a situation the critic expected to be hard or easy. Second, the entropy exploration term keeps the model from overcommitting to known patterns, which is essential for detecting attack variants it hasn't seen during training."*

---

**Q: How do you know 12 agents is the right number?**

*"The paper ties the agent count directly to the hardware — 12 threads on the i7-8700. It's an engineering decision rather than a theoretical one. In my reimplementation, if I use different hardware with more threads, I'd increase the agent count accordingly and expect a modest accuracy improvement."*

---

**Q: The NSL-KDD dataset is from 1998. How relevant is this?**

*"It's a fair concern and the paper acknowledges it. The value of NSL-KDD is not realism — it's that 17 unknown attack subtypes are deliberately held out of training, making it the most rigorous test of generalisation. The paper also validates on UNSW-NB15 and AWID which are from 2015, so there's corroborating evidence the approach holds on more modern data."*

---

**Q: What will you do differently in the reimplementation?**

*"I plan to reproduce the paper exactly first — same architecture, same hyperparameters, same datasets. Once I have matching results, I'd like to investigate the class imbalance problem for R2L and U2R, since the paper explicitly flags this as a weakness. That could be as simple as applying oversampling techniques during training, or as involved as adapting the reward function to weight minority classes more heavily."*

---

**Q: What do you need from me to start?**

*"Access to a machine with a multi-core CPU and 16 GB RAM, and confirmation of the preferred deep learning framework — PyTorch or TensorFlow. The datasets are all free to download. If there's any existing codebase for A3C that the lab uses, that would accelerate phase four significantly."*

---

> **Final tip:** In a meeting pod, the supervisor will likely interrupt with questions during the slides rather than waiting until the end. That's fine — answer directly and continue. The script is a guide, not a contract.
