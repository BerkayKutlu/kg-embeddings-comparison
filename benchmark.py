import random
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. MODELS: TransE, DistMult, RotatE
# ==========================================

class TransE(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, norm: int = 1, margin: float = 2.0):
        super().__init__()
        self.norm = norm
        self.margin = margin
        self.ent_emb = nn.Embedding(num_entities, dim)
        self.rel_emb = nn.Embedding(num_relations, dim)

        bound = 6.0 / (dim ** 0.5)
        nn.init.uniform_(self.ent_emb.weight, -bound, bound)
        nn.init.uniform_(self.rel_emb.weight, -bound, bound)
        self.normalize_entities()

    @torch.no_grad()
    def normalize_entities(self):
        self.ent_emb.weight.data = F.normalize(self.ent_emb.weight.data, p=2, dim=-1)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Higher score = more plausible triple (return negative distance)
        return -torch.norm(self.ent_emb(h) + self.rel_emb(r) - self.ent_emb(t), p=self.norm, dim=-1)

    def loss(self, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
        self.normalize_entities()
        num_pos = pos.size(0)
        num_neg = neg.size(0) // num_pos

        pos_dist = -self.score(pos[:, 0], pos[:, 1], pos[:, 2]).unsqueeze(1)
        neg_dist = -self.score(neg[:, 0], neg[:, 1], neg[:, 2]).view(num_pos, num_neg)
        return torch.clamp(self.margin + pos_dist - neg_dist, min=0.0).mean()


class DistMult(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, reg_weight: float = 1e-3):
        super().__init__()
        self.reg_weight = reg_weight
        self.ent_emb = nn.Embedding(num_entities, dim)
        self.rel_emb = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Bilinear dot product <h, r, t> (inherently symmetric)
        return torch.sum(self.ent_emb(h) * self.rel_emb(r) * self.ent_emb(t), dim=-1)

    def loss(self, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
        num_pos = pos.size(0)
        num_neg = neg.size(0) // num_pos

        pos_score = self.score(pos[:, 0], pos[:, 1], pos[:, 2]).unsqueeze(1)
        neg_score = self.score(neg[:, 0], neg[:, 1], neg[:, 2]).view(num_pos, num_neg)

        base_loss = F.softplus(-pos_score).mean() + F.softplus(neg_score).mean()
        reg = self.reg_weight * (
            self.ent_emb.weight.norm(p=2).pow(2) + self.rel_emb.weight.norm(p=2).pow(2)
        ) / num_pos
        return base_loss + reg


class RotatE(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, margin: float = 3.0):
        super().__init__()
        self.dim = dim
        self.margin = margin
        # Complex space: real and imaginary parts -> 2 * dim
        self.ent_emb = nn.Embedding(num_entities, dim * 2)
        # Relations modeled as element-wise rotations on the unit circle
        self.rel_phase = nn.Embedding(num_relations, dim)

        bound = 6.0 / (dim ** 0.5)
        nn.init.uniform_(self.ent_emb.weight, -bound, bound)
        nn.init.uniform_(self.rel_phase.weight, -torch.pi, torch.pi)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h_emb = self.ent_emb(h)
        t_emb = self.ent_emb(t)
        phase = self.rel_phase(r)

        h_re, h_im = torch.chunk(h_emb, 2, dim=-1)
        t_re, t_im = torch.chunk(t_emb, 2, dim=-1)
        r_re, r_im = torch.cos(phase), torch.sin(phase)

        # Complex Hadamard product: (h_re + i*h_im) * (r_re + i*r_im)
        rot_re = h_re * r_re - h_im * r_im
        rot_im = h_re * r_im + h_im * r_re

        diff_re = rot_re - t_re
        diff_im = rot_im - t_im
        dist = torch.sqrt(diff_re.pow(2) + diff_im.pow(2) + 1e-9).sum(dim=-1)
        return -dist

    def loss(self, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
        num_pos = pos.size(0)
        num_neg = neg.size(0) // num_pos

        pos_dist = -self.score(pos[:, 0], pos[:, 1], pos[:, 2]).unsqueeze(1)
        neg_dist = -self.score(neg[:, 0], neg[:, 1], neg[:, 2]).view(num_pos, num_neg)
        return torch.clamp(self.margin + pos_dist - neg_dist, min=0.0).mean()


# ==========================================
# 2. MULTI-PATTERN BENCHMARK DATASET
# ==========================================

def build_pattern_dataset():
    """
    Controlled KG benchmark testing 4 core relation patterns:
    1) Symmetry:      is_colleague(A, B) <-> is_colleague(B, A)
    2) Antisymmetry:  advises(A, B) -> NOT advises(B, A)
    3) Inversion:     advises(A, B) <-> advised_by(B, A)
    4) Composition:   works_in(A, Lab) & located_in(Lab, City) -> based_in(A, City)
    """
    train, test = [], []

    # 1. Symmetric relations (10 pairs)
    for i in range(10):
        a, b = f"Researcher_{i}_A", f"Researcher_{i}_B"
        train.append((a, "is_colleague", b))
        if i < 7:
            train.append((b, "is_colleague", a))
        else:
            test.append((b, "is_colleague", a))

    # 2 & 3. Antisymmetric & Inverse relations (10 pairs)
    for i in range(10):
        prof, student = f"Prof_{i}", f"PhD_{i}"
        train.append((prof, "advises", student))
        if i < 7:
            train.append((student, "advised_by", prof))
        else:
            test.append((student, "advised_by", prof))

    # 4. Composition relations (10 chains)
    for i in range(10):
        person, lab, city = f"Member_{i}", f"Lab_{i}", f"City_{i}"
        train.append((person, "works_in", lab))
        train.append((lab, "located_in", city))
        if i < 7:
            train.append((person, "based_in", city))
        else:
            test.append((person, "based_in", city))

    all_triples = train + test
    entities = sorted({h for h, _, _ in all_triples} | {t for _, _, t in all_triples})
    relations = sorted({r for _, r, _ in all_triples})

    ent2id = {e: i for i, e in enumerate(entities)}
    rel2id = {r: i for i, r in enumerate(relations)}

    train_ids = [(ent2id[h], rel2id[r], ent2id[t]) for h, r, t in train]
    test_ids = [(ent2id[h], rel2id[r], ent2id[t]) for h, r, t in test]
    return train_ids, test_ids, ent2id, rel2id


def sample_negatives(pos_triples, num_entities: int, true_set: set, num_neg: int = 8):
    neg = []
    for h, r, t in pos_triples:
        for _ in range(num_neg):
            if random.random() < 0.5:
                nh = random.randrange(num_entities)
                while (nh, r, t) in true_set:
                    nh = random.randrange(num_entities)
                neg.append((nh, r, t))
            else:
                nt = random.randrange(num_entities)
                while (h, r, nt) in true_set:
                    nt = random.randrange(num_entities)
                neg.append((h, r, nt))
    return neg


# ==========================================
# 3. FILTERED RANKING EVALUATION (MRR & Hits@K)
# ==========================================

@torch.no_grad()
def evaluate_filtered(model, test_triples, all_true_triples: set, num_entities: int, device):
    model.eval()
    ranks = []
    per_rel_rr = defaultdict(list)
    all_candidates = torch.arange(num_entities, device=device)

    for h, r, t in test_triples:
        # Tail prediction: (h, r, ?)
        h_batch = torch.full((num_entities,), h, dtype=torch.long, device=device)
        r_batch = torch.full((num_entities,), r, dtype=torch.long, device=device)
        scores = model.score(h_batch, r_batch, all_candidates)

        # Filter out other known true triples
        for cand_t in range(num_entities):
            if cand_t != t and (h, r, cand_t) in all_true_triples:
                scores[cand_t] = -1e9

        target_score = scores[t]
        rank = int((scores > target_score).sum().item()) + 1
        ranks.append(rank)
        per_rel_rr[r].append(1.0 / rank)

    ranks_t = torch.tensor(ranks, dtype=torch.float32)
    return {
        "MRR": (1.0 / ranks_t).mean().item(),
        "Hits@1": (ranks_t <= 1).float().mean().item(),
        "Hits@3": (ranks_t <= 3).float().mean().item(),
        "Hits@10": (ranks_t <= 10).float().mean().item(),
        "per_rel_mrr": {r: sum(vals) / len(vals) for r, vals in per_rel_rr.items()},
    }


# ==========================================
# 4. TRAINING & BENCHMARK RUNNER
# ==========================================

def train_and_eval(model: nn.Module, train_ids, test_ids, all_true_set, num_entities, device, epochs=600):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(epochs):
        model.train()
        neg_ids = sample_negatives(train_ids, num_entities, all_true_set, num_neg=8)
        pos_tensor = torch.tensor(train_ids, dtype=torch.long, device=device)
        neg_tensor = torch.tensor(neg_ids, dtype=torch.long, device=device)

        optimizer.zero_grad()
        loss = model.loss(pos_tensor, neg_tensor)
        loss.backward()
        optimizer.step()

    return evaluate_filtered(model, test_ids, all_true_set, num_entities, device)


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ids, test_ids, ent2id, rel2id = build_pattern_dataset()
    id2rel = {i: r for r, i in rel2id.items()}
    all_true_set = set(train_ids) | set(test_ids)
    num_entities, num_relations = len(ent2id), len(rel2id)

    models = {
        "TransE": TransE(num_entities, num_relations, dim=64, norm=1, margin=2.0),
        "DistMult": DistMult(num_entities, num_relations, dim=64, reg_weight=1e-3),
        "RotatE": RotatE(num_entities, num_relations, dim=64, margin=3.0),
    }

    results = {
        name: train_and_eval(model, train_ids, test_ids, all_true_set, num_entities, device, epochs=600)
        for name, model in models.items()
    }

    print(f"{'Model':<10} | {'MRR':>6} | {'Hits@1':>6} | {'Hits@3':>6} | {'Hits@10':>7}")
    print("-" * 48)
    for name, m in results.items():
        print(f"{name:<10} | {m['MRR']:>6.3f} | {m['Hits@1']:>6.3f} | {m['Hits@3']:>6.3f} | {m['Hits@10']:>7.3f}")

    print("\nFiltered MRR by Relation Pattern:")
    test_rel_ids = sorted({r for _, r, _ in test_ids})
    header = f"{'Relation (Pattern)':<22} | " + " | ".join(f"{name:>8}" for name in models)
    print(header)
    print("-" * len(header))
    for r_id in test_rel_ids:
        row = f"{id2rel[r_id]:<22} | " + " | ".join(
            f"{results[name]['per_rel_mrr'][r_id]:>8.3f}" for name in models
        )
        print(row)