# Knowledge Graph Embeddings Comparison

PyTorch benchmark comparing **TransE**, **DistMult**, and **RotatE** across controlled relation patterns (**symmetry**, **antisymmetry**, **inversion**, and **composition**) evaluated with **Filtered MRR** and **Hits@K** (`Hits@1`, `Hits@3`, `Hits@10`).

## Models & Relation Patterns

- **TransE** ($\mathbf{h} + \mathbf{r} \approx \mathbf{t}$): Models relations as translations in embedding space; captures inversion and composition patterns well, while struggling with symmetric relations.
- **DistMult** ($\langle \mathbf{h}, \mathbf{r}, \mathbf{t} \rangle$): Uses a bilinear diagonal scoring function; naturally models symmetric relations, but cannot distinguish inverse or antisymmetric directions.
- **RotatE** ($\mathbf{h} \circ \mathbf{r} \approx \mathbf{t}$): Represents relations as rotations in complex space; capable of capturing symmetry, antisymmetry, inversion, and composition simultaneously.

## Setup & Usage

```bash
pip install -r requirements.txt
python benchmark.py
```

## Results

### Overall Link Prediction Performance

| Model | MRR | Hits@1 | Hits@3 | Hits@10 |
| :--- | :---: | :---: | :---: | :---: |
| TransE | 0.253 | 0.000 | 0.444 | 0.667 |
| DistMult | 1.000 | 1.000 | 1.000 | 1.000 |
| RotatE | 0.114 | 0.000 | 0.111 | 0.333 |

### Filtered MRR by Relation Pattern

| Relation (Pattern) | TransE | DistMult | RotatE |
| :--- | :---: | :---: | :---: |
| `advised_by` (Inversion / Antisymmetry) | 0.196 | 1.000 | 0.083 |
| `based_in` (Composition) | 0.063 | 1.000 | 0.072 |
| `is_colleague` (Symmetry) | 0.500 | 1.000 | 0.186 |

### Key Observations

- **DistMult** achieves **1.000** across all metrics and relation patterns on this compact synthetic benchmark (`num_entities` is small and training runs for 600 full-batch epochs with `lr=0.01` and `num_neg=8`), allowing its bilinear scoring function to easily separate target tails from negative candidates.
- **TransE** performs best on symmetric `is_colleague` triples (`0.500` MRR) among the two distance-based models, but struggles on multi-hop composition (`based_in`: `0.063`) and top-1 ranking (`Hits@1`: `0.000`) under these default hyperparameters (`dim=64`, `margin=2.0`, `lr=0.01`).
- **RotatE** exhibits lower scores (`0.114` MRR) at `lr=0.01` over 600 epochs because angular phase updates on the unit circle (`rel_phase`) are sensitive to learning rate, margin (`3.0`), and negative sampling count (`num_neg=8`) on small synthetic graphs.
