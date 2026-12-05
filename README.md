# Knowledge Graph Embeddings Comparison

PyTorch benchmark comparing **TransE**, **DistMult**, **RotatE**, and a simplified **TorusE** (L1) on controlled relation patterns (**symmetry**, **antisymmetry**, **inversion**, **composition**), evaluated with **Filtered MRR** and **Hits@K** (`Hits@1`, `Hits@3`, `Hits@10`). Antisymmetry is checked with a separate direction-accuracy test.

## Models & Relation Patterns

- **TransE** ($\mathbf{h} + \mathbf{r} \approx \mathbf{t}$): Relations as translations; can model inversion and composition. Symmetric relations are possible only in a degenerate way ($\mathbf{r} \approx 0$); this benchmark does not isolate that weakness.
- **DistMult** ($\langle \mathbf{h}, \mathbf{r}, \mathbf{t} \rangle$): Bilinear diagonal scoring; models symmetry naturally. Its score is identical for $(h,r,t)$ and $(t,r,h)$, so it cannot encode direction (antisymmetry). It can fit inverse relation pairs only by giving both relations the same embedding.
- **RotatE** ($\mathbf{h} \circ \mathbf{r} \approx \mathbf{t}$): Relations as rotations in complex space; in principle models symmetry, antisymmetry, inversion, and composition. Hyperparameters were not tuned here (see Limitations).
- **TorusE-L1** ($\mathbf{h} + \mathbf{r} \approx \mathbf{t}$ on the torus $[0,1)^d$): Translation with wrap-around L1 distance. Simplified variant, not the exact setup of Ebisu & Ichise (2018).

## Dataset

Synthetic KG with a shared pool of 400 entities (360 people, 30 labs, 10 cities), regenerated for every seed. For each pattern, 300 instances are created and 30% (90) are held out. The supporting facts of every held-out triple stay in the training set:

| Pattern | In train | Held out (test) |
|---|---|---|
| Symmetry | `(a, is_colleague, b)` | `(b, is_colleague, a)` |
| Inversion | `(p, advises, s)` | `(s, advised_by, p)` |
| Composition | `works_in`, `located_in` | `(person, based_in, city)` |

Training: full-batch Adam (lr 0.01), embedding dim 64, 8 negatives per positive, sampled against training triples only. Evaluation: filtered ranking in both head and tail direction; ties get the average rank.

## Setup & Usage

```
pip install -r requirements.txt
python benchmark.py --seeds 5 --epochs 600 --out results.md
```

Runs on CPU in a few minutes. Each seed regenerates the synthetic dataset.

## Results

Setup: 400 entities, 270 held-out test triples (evaluated in both head and tail direction), 5 seeds, 600 epochs. Random-ranking MRR is about 0.016. Values are mean ± population std over seeds; each seed regenerates the synthetic dataset.

### Overall filtered link prediction

| Model | MRR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|
| TransE | 0.363 ± 0.019 | 0.038 ± 0.015 | 0.667 ± 0.034 | 0.801 ± 0.015 |
| DistMult | 0.665 ± 0.008 | 0.560 ± 0.010 | 0.747 ± 0.013 | 0.839 ± 0.016 |
| RotatE | 0.131 ± 0.028 | 0.052 ± 0.016 | 0.125 ± 0.031 | 0.301 ± 0.067 |
| TorusE-L1 | 0.450 ± 0.032 | 0.352 ± 0.044 | 0.498 ± 0.033 | 0.640 ± 0.009 |

### Filtered MRR by relation pattern (held-out triples)

| Relation (pattern) | TransE | DistMult | RotatE | TorusE-L1 |
|---|---|---|---|---|
| `is_colleague` (symmetry) | 0.449 ± 0.010 | 1.000 ± 0.000 | 0.139 ± 0.054 | 0.532 ± 0.045 |
| `advised_by` (inversion of `advises`) | 0.374 ± 0.032 | 0.735 ± 0.017 | 0.104 ± 0.009 | 0.771 ± 0.061 |
| `based_in` (composition of `works_in` and `located_in`) | 0.266 ± 0.031 | 0.261 ± 0.026 | 0.150 ± 0.034 | 0.046 ± 0.010 |

### Sanity checks

| Check | TransE | DistMult | RotatE | TorusE-L1 |
|---|---|---|---|---|
| Direction accuracy on `advises` (1.0 = correct direction, 0.5 = cannot tell) | 1.000 ± 0.000 | 0.500 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Relation-blind MRR (wrong relation; should be low) | 0.060 ± 0.005 | 0.063 ± 0.007 | 0.034 ± 0.006 | 0.016 ± 0.004 |

### Key observations

- **DistMult has the best overall MRR (0.665), but it cannot tell direction.** It is perfect on symmetry (1.000) and strong on inversion (0.735), yet its direction accuracy on `advises` is exactly 0.5, as expected from its symmetric score. MRR on held-out triples does not reveal this; the direction test does. The other three models score 1.0.
- **Models use the relation.** With a wrong relation, MRR drops to 0.016-0.063 for every model (random ≈ 0.016), so the benchmark is not solvable by entity embeddings alone.
- **Inversion:** TorusE-L1 (0.771 ± 0.061) and DistMult (0.735 ± 0.017) are not clearly separable; TransE (0.374) and RotatE (0.104) are lower.
- **Composition is hard for all models** (MRR ≤ 0.27; TransE and DistMult about 0.26, RotatE 0.150, TorusE-L1 0.046). With no hyperparameter tuning, I draw no model comparison from it.
- **TransE reaches the top 3 often (Hits@3 0.667) but rarely the top 1 (Hits@1 0.038).**
- **RotatE underperforms (MRR 0.131)** despite being able to model all four patterns in principle. I did not tune it and did not find the cause.

### Limitations

- Synthetic data with 3 evaluated relations; results do not transfer to real KGs such as FB15k-237 or WN18RR.
- No hyperparameter search; all models share learning rate, embedding dimension, and number of negatives. The RotatE and TorusE-L1 results may mainly reflect untuned settings.
- TorusE-L1 is a simplified variant, not the setup of Ebisu & Ichise (2018). RotatE uses a margin loss without self-adversarial negative sampling.
- Antisymmetry is measured only through direction accuracy on training `advises` triples, not through held-out MRR.
- DistMult is trained with a logistic loss, the other models with a margin ranking loss, so the overall MRR comparison is not controlled for the loss function.
