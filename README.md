# Knowledge Graph Embeddings Comparison

PyTorch benchmark comparing **TransE**, **DistMult**, **RotatE**, and a simplified **TorusE** (L1) on controlled relation patterns (**symmetry**, **antisymmetry**, **inversion**, **composition**), evaluated with **Filtered MRR** and **Hits@K** (`Hits@1`, `Hits@3`, `Hits@10`). Antisymmetry is checked with a separate direction-accuracy test.

## Models & Relation Patterns

- **TransE** ($\mathbf{h} + \mathbf{r} \approx \mathbf{t}$): Relations as translations; can model inversion and composition, but cannot model symmetric relations (it would force $\mathbf{r} \approx 0$).
- **DistMult** ($\langle \mathbf{h}, \mathbf{r}, \mathbf{t} \rangle$): Bilinear diagonal scoring; models symmetry naturally. Its score is identical for $(h,r,t)$ and $(t,r,h)$, so it cannot encode direction (antisymmetry). It can fit inverse relation pairs only by giving both relations the same embedding.
- **RotatE** ($\mathbf{h} \circ \mathbf{r} \approx \mathbf{t}$): Relations as rotations in complex space; in principle models symmetry, antisymmetry, inversion, and composition. Hyperparameters were not tuned here (see Limitations).
- **TorusE-L1** ($\mathbf{h} + \mathbf{r} \approx \mathbf{t}$ on the torus $[0,1)^d$): Translation with wrap-around L1 distance. Simplified variant, not the exact setup of Ebisu & Ichise (2018).

## Setup & Usage

```
pip install -r requirements.txt
python benchmark.py --seeds 5 --epochs 600 --out results.md
```

Runs on CPU in a few minutes. Each seed regenerates the synthetic dataset.

## Results

Setup: 400 entities, 270 held-out test triples (evaluated in both head and tail direction), 5 seeds, 600 epochs. Random-ranking MRR is about 0.016. Mean ± std over seeds.

### Overall filtered link prediction

| Model | MRR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|
| TransE | 0.356 ± 0.019 | 0.030 ± 0.006 | 0.650 ± 0.041 | 0.799 ± 0.017 |
| DistMult | 0.661 ± 0.007 | 0.558 ± 0.013 | 0.740 ± 0.012 | 0.830 ± 0.012 |
| RotatE | 0.128 ± 0.034 | 0.049 ± 0.017 | 0.124 ± 0.040 | 0.295 ± 0.086 |
| TorusE-L1 | 0.447 ± 0.036 | 0.352 ± 0.048 | 0.490 ± 0.039 | 0.636 ± 0.010 |

### Filtered MRR by relation pattern (held-out triples)

| Relation (pattern) | TransE | DistMult | RotatE | TorusE-L1 |
|---|---|---|---|---|
| `is_colleague` (symmetry) | 0.454 ± 0.011 | 1.000 ± 0.000 | 0.136 ± 0.066 | 0.524 ± 0.049 |
| `advised_by` (inversion of `advises`) | 0.370 ± 0.045 | 0.735 ± 0.022 | 0.107 ± 0.008 | 0.772 ± 0.068 |
| `based_in` (composition) | 0.246 ± 0.010 | 0.248 ± 0.021 | 0.142 ± 0.040 | 0.046 ± 0.007 |

### Sanity checks

| Check | TransE | DistMult | RotatE | TorusE-L1 |
|---|---|---|---|---|
| Direction accuracy on `advises` (1.0 = correct direction, 0.5 = cannot tell) | 1.000 | 0.500 | 1.000 | 1.000 |
| Relation-blind MRR (wrong relation; should be low) | 0.059 | 0.063 | 0.033 | 0.017 |

### Key observations

- **DistMult has the best overall MRR, but it cannot tell direction.** It is perfect on symmetry (1.000) and strong on inversion (0.735), yet its direction accuracy on `advises` is exactly 0.5, as expected from its symmetric score. MRR on held-out triples does not reveal this; the direction test does. The other three models score 1.0.
- **Models use the relation.** With a wrong relation, MRR drops to 0.02-0.06 for every model (random ≈ 0.016), so the benchmark is not solvable by entity embeddings alone.
- **TorusE-L1 is best on inversion (0.772) and worst on composition (0.046).** TransE reaches top-3 often (Hits@3 0.650) but rarely top-1 (Hits@1 0.030).
- **Composition is hard for all models** (MRR ≤ 0.25), so no model comparison is drawn from it.
- **RotatE underperforms (MRR 0.128)** despite being able to model all four patterns in principle. I did not tune it and did not find the cause.

### Limitations

- Synthetic data with 3 evaluated relations; results do not transfer to real KGs such as FB15k-237 or WN18RR.
- No hyperparameter search; all models share lr, dimension, and number of negatives. The RotatE and TorusE-L1 results may mainly reflect untuned settings.
- TorusE-L1 is a simplified variant, not the setup of Ebisu & Ichise (2018). RotatE uses a margin loss without self-adversarial negative sampling.
- Antisymmetry is measured only through direction accuracy, not through held-out MRR.
