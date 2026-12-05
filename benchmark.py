"""
KG embedding benchmark: TransE, DistMult, RotatE (+ TorusE-L1) on controlled relation patterns.

Checks included:
- Negative sampling avoids TRAIN triples only (no test leakage).
- One shared entity pool; held-out triples (symmetry, inversion, composition) always have
  their supporting facts in train.
- Head AND tail prediction, filtered ranking, ties get the average rank.
- Direction accuracy on `advises` (antisymmetry check): score(h,r,t) > score(t,r,h)? Ties count 0.5.
- Relation-blind sanity check: rank t for (h, WRONG relation, ?). High MRR => relation is ignored.
- Several seeds, mean +- std. Each seed regenerates the dataset too.

Usage:
    python benchmark.py                      # 5 seeds, 600 epochs
    python benchmark.py --seeds 3 --epochs 300 --out results.md
"""
import argparse
import random
import statistics as st
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. MODELS  (score: higher = more plausible)
# ==========================================


class TransE(nn.Module):
    def __init__(self, n_ent, n_rel, dim=64, norm=1, margin=2.0):
        super().__init__()
        self.norm, self.margin = norm, margin
        self.ent_emb = nn.Embedding(n_ent, dim)
        self.rel_emb = nn.Embedding(n_rel, dim)
        bound = 6.0 / dim**0.5
        nn.init.uniform_(self.ent_emb.weight, -bound, bound)
        nn.init.uniform_(self.rel_emb.weight, -bound, bound)

    @torch.no_grad()
    def normalize_entities(self):
        self.ent_emb.weight.data = F.normalize(self.ent_emb.weight.data, p=2, dim=-1)

    def score(self, h, r, t):
        return -torch.norm(self.ent_emb(h) + self.rel_emb(r) - self.ent_emb(t), p=self.norm, dim=-1)

    def loss(self, pos, neg):
        self.normalize_entities()
        return margin_loss(self, pos, neg, self.margin)


class DistMult(nn.Module):
    def __init__(self, n_ent, n_rel, dim=64, reg_weight=1e-3):
        super().__init__()
        self.reg_weight = reg_weight
        self.ent_emb = nn.Embedding(n_ent, dim)
        self.rel_emb = nn.Embedding(n_rel, dim)
        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def score(self, h, r, t):
        return torch.sum(self.ent_emb(h) * self.rel_emb(r) * self.ent_emb(t), dim=-1)

    def loss(self, pos, neg):
        n_pos = pos.size(0)
        n_neg = neg.size(0) // n_pos
        pos_s = self.score(pos[:, 0], pos[:, 1], pos[:, 2])
        neg_s = self.score(neg[:, 0], neg[:, 1], neg[:, 2])
        base = F.softplus(-pos_s).mean() + F.softplus(neg_s).mean()
        reg = self.reg_weight * (self.ent_emb.weight.pow(2).sum() + self.rel_emb.weight.pow(2).sum()) / n_pos
        return base + reg


class RotatE(nn.Module):
    def __init__(self, n_ent, n_rel, dim=64, margin=3.0):
        super().__init__()
        self.margin = margin
        self.ent_emb = nn.Embedding(n_ent, dim * 2)  # [re | im]
        self.rel_phase = nn.Embedding(n_rel, dim)
        # Init range from the original RotatE paper: (gamma + eps) / dim
        r = (margin + 2.0) / dim
        nn.init.uniform_(self.ent_emb.weight, -r, r)
        nn.init.uniform_(self.rel_phase.weight, -torch.pi, torch.pi)

    def score(self, h, r, t):
        h_re, h_im = torch.chunk(self.ent_emb(h), 2, dim=-1)
        t_re, t_im = torch.chunk(self.ent_emb(t), 2, dim=-1)
        phase = self.rel_phase(r)
        r_re, r_im = torch.cos(phase), torch.sin(phase)
        d_re = h_re * r_re - h_im * r_im - t_re
        d_im = h_re * r_im + h_im * r_re - t_im
        return -torch.sqrt(d_re.pow(2) + d_im.pow(2) + 1e-9).sum(dim=-1)

    def loss(self, pos, neg):
        return margin_loss(self, pos, neg, self.margin)


class TorusE(nn.Module):
    """Simplified TorusE: L1 distance on the torus [0,1)^d (not the paper's exact training setup)."""

    def __init__(self, n_ent, n_rel, dim=64, margin=2.0):
        super().__init__()
        self.margin = margin
        self.ent_emb = nn.Embedding(n_ent, dim)
        self.rel_emb = nn.Embedding(n_rel, dim)
        nn.init.uniform_(self.ent_emb.weight, 0.0, 1.0)
        nn.init.uniform_(self.rel_emb.weight, 0.0, 1.0)

    def score(self, h, r, t):
        x = torch.remainder(self.ent_emb(h) + self.rel_emb(r) - self.ent_emb(t), 1.0)
        return -torch.minimum(x, 1.0 - x).sum(dim=-1)

    def loss(self, pos, neg):
        return margin_loss(self, pos, neg, self.margin)


def margin_loss(model, pos, neg, margin):
    n_pos = pos.size(0)
    n_neg = neg.size(0) // n_pos
    pos_d = -model.score(pos[:, 0], pos[:, 1], pos[:, 2]).unsqueeze(1)
    neg_d = -model.score(neg[:, 0], neg[:, 1], neg[:, 2]).view(n_pos, n_neg)
    return torch.clamp(margin + pos_d - neg_d, min=0.0).mean()


# ==========================================
# 2. DATASET: shared entity pool, 4 patterns
# ==========================================

REL = {"is_colleague": 0, "advises": 1, "advised_by": 2, "works_in": 3, "located_in": 4, "based_in": 5}
PATTERN = {
    "is_colleague": "symmetry",
    "advised_by": "inversion (of advises)",
    "based_in": "composition (works_in o located_in)",
}


def build_dataset(seed, n_entities=400, n_labs=30, n_cities=10, n_pairs=300, test_frac=0.3):
    """
    Held-out triples (test) always have their 'support' in train:
      symmetry:    (a, is_colleague, b) in train  ->  test (b, is_colleague, a)
      inversion:   (p, advises, s)      in train  ->  test (s, advised_by, p)
      composition: works_in + located_in in train ->  test (person, based_in, city)
    """
    rng = random.Random(seed)
    ids = list(range(n_entities))
    rng.shuffle(ids)
    cities = ids[:n_cities]
    labs = ids[n_cities : n_cities + n_labs]
    people = ids[n_cities + n_labs :]  # appear in ALL person-level relations
    n_test = int(test_frac * n_pairs)
    train, test = set(), []

    # 1. symmetry
    seen, pairs = set(), []
    while len(pairs) < n_pairs:
        a, b = rng.sample(people, 2)
        if frozenset((a, b)) in seen:
            continue
        seen.add(frozenset((a, b)))
        pairs.append((a, b))
    for k, (a, b) in enumerate(pairs):
        train.add((a, REL["is_colleague"], b))
        (test.append if k < n_test else train.add)((b, REL["is_colleague"], a))

    # 2+3. antisymmetry + inversion (never both directions of `advises`)
    seen, pairs = set(), []
    while len(pairs) < n_pairs:
        p, s = rng.sample(people, 2)
        if (p, s) in seen or (s, p) in seen:
            continue
        seen.add((p, s))
        pairs.append((p, s))
    for k, (p, s) in enumerate(pairs):
        train.add((p, REL["advises"], s))
        (test.append if k < n_test else train.add)((s, REL["advised_by"], p))

    # 4. composition: person -works_in-> lab -located_in-> city  =>  person -based_in-> city
    lab_city = {lab: rng.choice(cities) for lab in labs}
    for lab, city in lab_city.items():
        train.add((lab, REL["located_in"], city))
    members = rng.sample(people, n_pairs)
    for k, person in enumerate(members):
        lab = rng.choice(labs)
        train.add((person, REL["works_in"], lab))
        triple = (person, REL["based_in"], lab_city[lab])
        (test.append if k < n_test else train.add)(triple)

    assert not (train & set(test)), "train/test overlap"
    return sorted(train), test, n_entities, len(REL)


# ==========================================
# 3. NEGATIVE SAMPLING (against TRAIN only)
# ==========================================


def encode(t, n_ent, n_rel):
    return (t[:, 0] * n_rel + t[:, 1]) * n_ent + t[:, 2]


class NegSampler:
    def __init__(self, train, n_ent, n_rel, n_neg, device):
        self.n_ent, self.n_rel, self.n_neg = n_ent, n_rel, n_neg
        self.keys = encode(torch.tensor(train, dtype=torch.long, device=device), n_ent, n_rel)

    def __call__(self, pos):
        m = pos.size(0) * self.n_neg
        rep = pos.repeat_interleave(self.n_neg, dim=0)  # matches loss's view(n_pos, n_neg)
        head = torch.rand(m, device=pos.device) < 0.5
        neg = rep.clone()
        bad = torch.ones(m, dtype=torch.bool, device=pos.device)
        for _ in range(20):  # resample corruptions that happen to be true train triples
            rnd = torch.randint(self.n_ent, (m,), device=pos.device)
            neg[:, 0] = torch.where(bad & head, rnd, neg[:, 0])
            neg[:, 2] = torch.where(bad & ~head, rnd, neg[:, 2])
            bad = torch.isin(encode(neg, self.n_ent, self.n_rel), self.keys)
            if not bad.any():
                break
        return neg


# ==========================================
# 4. EVALUATION
# ==========================================


@torch.no_grad()
def rank_triples(model, triples, n_ent, device, known_t=None, known_h=None, modes=("tail", "head"), chunk=128):
    """Filtered ranks with average-rank tie handling. Returns (ranks, relation_ids)."""
    model.eval()
    triples = torch.tensor(triples, dtype=torch.long, device=device)
    cand = torch.arange(n_ent, device=device)[None, :]
    ranks, rels = [], []
    for mode in modes:
        for i in range(0, len(triples), chunk):
            b = triples[i : i + chunk]
            h, r, t = b[:, 0:1], b[:, 1:2], b[:, 2:3]
            if mode == "tail":
                scores, target = model.score(h, r, cand), b[:, 2]
            else:
                scores, target = model.score(cand, r, t), b[:, 0]
            known = known_t if mode == "tail" else known_h
            if known is not None:
                rows, cols = [], []
                for j, (hh, rr, tt) in enumerate(b.tolist()):
                    key = (hh, rr) if mode == "tail" else (rr, tt)
                    tgt = tt if mode == "tail" else hh
                    for c in known[key]:
                        if c != tgt:
                            rows.append(j)
                            cols.append(c)
                if rows:
                    scores[torch.tensor(rows), torch.tensor(cols)] = float("-inf")
            tgt_score = scores.gather(1, target[:, None])
            greater = (scores > tgt_score).sum(1).float()
            equal = (scores == tgt_score).sum(1).float()
            ranks.append(1.0 + greater + 0.5 * (equal - 1.0))
            rels.append(b[:, 1])
    return torch.cat(ranks), torch.cat(rels)


def summarize(ranks, rels):
    out = {
        "MRR": (1.0 / ranks).mean().item(),
        "Hits@1": (ranks <= 1).float().mean().item(),
        "Hits@3": (ranks <= 3).float().mean().item(),
        "Hits@10": (ranks <= 10).float().mean().item(),
    }
    for r in rels.unique().tolist():
        out[f"mrr:{r}"] = (1.0 / ranks[rels == r]).mean().item()
    return out


@torch.no_grad()
def direction_accuracy(model, train, device):
    """Fraction of `advises` triples where score(h,r,t) > score(t,r,h). Antisymmetry check."""
    model.eval()
    x = torch.tensor([t for t in train if t[1] == REL["advises"]], dtype=torch.long, device=device)
    h, r, t = x[:, 0], x[:, 1], x[:, 2]
    diff = model.score(h, r, t) - model.score(t, r, h)
    tol = 1e-5  # float noise must not decide: a symmetric scorer (DistMult) gets ties
    correct = (diff > tol).float() + 0.5 * (diff.abs() <= tol).float()
    return correct.mean().item()


@torch.no_grad()
def relation_blind_mrr(model, test, n_ent, n_rel, device, seed):
    """Replace the relation with a wrong one, no filtering. High MRR => relation is ignored."""
    g = random.Random(seed + 999)
    wrong = [(h, (r + g.randrange(1, n_rel)) % n_rel, t) for h, r, t in test]
    ranks, _ = rank_triples(model, wrong, n_ent, device, modes=("tail",))
    return (1.0 / ranks).mean().item()


# ==========================================
# 5. RUNNER
# ==========================================

MODELS = {
    "TransE": lambda E, R: TransE(E, R, dim=64, norm=1, margin=2.0),
    "DistMult": lambda E, R: DistMult(E, R, dim=64, reg_weight=1e-3),
    "RotatE": lambda E, R: RotatE(E, R, dim=64, margin=3.0),
    "TorusE-L1": lambda E, R: TorusE(E, R, dim=64, margin=2.0),
}


def run_one(name, seed, epochs, device):
    random.seed(seed)
    torch.manual_seed(seed)
    train, test, E, R = build_dataset(seed)
    all_true = set(train) | set(test)
    known_t, known_h = defaultdict(set), defaultdict(set)
    for h, r, t in all_true:
        known_t[(h, r)].add(t)
        known_h[(r, t)].add(h)

    model = MODELS[name](E, R).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    sampler = NegSampler(train, E, R, n_neg=8, device=device)
    pos = torch.tensor(train, dtype=torch.long, device=device)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        model.loss(pos, sampler(pos)).backward()
        opt.step()

    ranks, rels = rank_triples(model, test, E, device, known_t, known_h)
    res = summarize(ranks, rels)
    res["direction_acc"] = direction_accuracy(model, train, device)
    res["blind_mrr"] = relation_blind_mrr(model, test, E, R, device, seed)
    return res, len(test), E


def fmt(vals):
    return f"{st.mean(vals):.3f} ± {st.pstdev(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--out", type=str, default=None, help="write markdown tables to this file")
    args, _ = ap.parse_known_args()  # also works inside Jupyter/Colab
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    agg = {m: defaultdict(list) for m in MODELS}
    n_test = n_ent = 0
    for m in MODELS:
        for s in range(args.seeds):
            res, n_test, n_ent = run_one(m, s, args.epochs, device)
            for k, v in res.items():
                agg[m][k].append(v)
            print(f"[{m} seed={s}] MRR={res['MRR']:.3f} dir_acc={res['direction_acc']:.3f} blind={res['blind_mrr']:.3f}", flush=True)

    lines = [
        f"Setup: {n_ent} entities, {n_test} test triples x 2 directions, {args.seeds} seeds, {args.epochs} epochs. "
        f"Random-ranking MRR is about {sum(1 / i for i in range(1, n_ent + 1)) / n_ent:.3f}.",
        "",
        "### Overall filtered link prediction (mean ± std over seeds)",
        "",
        "| Model | MRR | Hits@1 | Hits@3 | Hits@10 |",
        "|---|---|---|---|---|",
    ]
    for m in MODELS:
        a = agg[m]
        lines.append(f"| {m} | {fmt(a['MRR'])} | {fmt(a['Hits@1'])} | {fmt(a['Hits@3'])} | {fmt(a['Hits@10'])} |")

    lines += ["", "### Filtered MRR on held-out triples by pattern", "", "| Relation (pattern) | " + " | ".join(MODELS) + " |",
              "|---|" + "---|" * len(MODELS)]
    for rel, pat in PATTERN.items():
        key = f"mrr:{REL[rel]}"
        lines.append(f"| `{rel}` ({pat}) | " + " | ".join(fmt(agg[m][key]) for m in MODELS) + " |")

    lines += ["", "### Sanity checks", "",
              "| Check | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS),
              "| Direction accuracy on `advises` (1.0 = correct direction, 0.5 = cannot tell) | "
              + " | ".join(fmt(agg[m]["direction_acc"]) for m in MODELS) + " |",
              "| Relation-blind MRR (wrong relation; should be LOW) | "
              + " | ".join(fmt(agg[m]["blind_mrr"]) for m in MODELS) + " |"]
    text = "\n".join(lines)
    print("\n" + text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
