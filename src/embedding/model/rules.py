# frequent itemsets and association rules (lecture 05): Apriori and FP-growth written out, so the two can be checked
# against each other, and rules with support, confidence and lift. Transactions are the rows of a 0/1 matrix (one column
# per item, e.g. "Effusion", "view=AP", "cluster=17")
import itertools
from collections import defaultdict

import numpy as np
import pandas as pd


def item_matrix(columns: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """(N, n_items) bool matrix and the item names, from {item name: (N,) bool}."""
    names = list(columns)
    return np.column_stack([np.asarray(columns[c], bool) for c in names]), names


def one_hot_items(values: pd.Series | np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """{f"{prefix}={v}": (N,) bool} for every value v of a categorical column (missing values get no item)."""
    s = pd.Series(np.asarray(values))
    return {f"{prefix}={v}": (s == v).to_numpy() for v in sorted(s.dropna().unique(), key=str)}


def _min_count(min_support: float, n: int) -> int:
    return max(1, int(np.ceil(min_support * n - 1e-9)))


# ---------------------------------------------------------------- Apriori [Agrawal & Srikant 1994]

def apriori(X: np.ndarray, min_support: float, max_len: int | None = None) -> dict[frozenset, int]:
    """{itemset (frozenset of column numbers): support count} of every itemset in at least `min_support` of the rows.

    Level by level: the frequent (k-1)-itemsets (sorted tuples) sharing their first k-2 items are joined into candidate
    k-itemsets; a candidate with an infrequent (k-1)-subset is pruned (anti-monotonicity: a superset of an infrequent
    itemset is infrequent); then the support of the remaining ones is counted in one pass over the data (here: the AND of
    their columns, packed into bits, and a population count)."""
    X = np.asarray(X, bool)
    n = len(X)
    need = _min_count(min_support, n)
    bits = np.packbits(X, axis=0)  # (ceil(N / 8), n_items): column j's rows as bits
    count = lambda cols: int(np.bitwise_count(np.bitwise_and.reduce(bits[:, list(cols)], axis=1)).sum())

    freq: dict[frozenset, int] = {}
    level = {}
    for j in range(X.shape[1]):
        c = int(X[:, j].sum())
        if c >= need:
            level[(j,)] = c
    k = 1
    while level:
        freq.update({frozenset(s): c for s, c in level.items()})
        if max_len is not None and k >= max_len:
            break
        prev = sorted(level)
        prev_set = set(prev)
        candidates = []
        for a, b in itertools.combinations(prev, 2):  # join: same first k-1 items
            if a[:-1] != b[:-1]:
                continue
            cand = a + (b[-1],) if a[-1] < b[-1] else b + (a[-1],)
            if all(sub in prev_set for sub in itertools.combinations(cand, k)):  # prune
                candidates.append(cand)
        level = {}
        for cand in candidates:  # support counting
            c = count(cand)
            if c >= need:
                level[cand] = c
        k += 1
    return freq


# ---------------------------------------------------------------- FP-growth [Han, Pei & Yin 2000]

class _Node:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item, parent):
        self.item, self.count, self.parent, self.children = item, 0, parent, {}


def _build_tree(transactions: list[tuple[tuple, int]], need: int):
    """FP-tree of (items, count) transactions: only items with total count >= `need`, inserted in decreasing order of
    their count, so transactions sharing frequent items share a path. Returns (header: item -> its nodes, item counts)."""
    counts = defaultdict(int)
    for items, c in transactions:
        for i in items:
            counts[i] += c
    keep = {i: c for i, c in counts.items() if c >= need}
    rank = {i: r for r, i in enumerate(sorted(keep, key=lambda i: (-keep[i], i)))}
    root, header = _Node(None, None), defaultdict(list)
    for items, c in transactions:
        node = root
        for i in sorted((i for i in items if i in keep), key=rank.__getitem__):
            child = node.children.get(i)
            if child is None:
                child = node.children[i] = _Node(i, node)
                header[i].append(child)
            child.count += c
            node = child
    return header, keep


def fpgrowth(X: np.ndarray, min_support: float, max_len: int | None = None) -> dict[frozenset, int]:
    """The same result as `apriori`, by recursive suffix-based pattern growth on FP-trees: no candidate generation.
    For each frequent item (least frequent first), its conditional pattern base (the paths above its nodes, with their
    counts) becomes a new, smaller FP-tree, mined recursively for itemsets ending with that item."""
    X = np.asarray(X, bool)
    need = _min_count(min_support, len(X))
    rows, row_counts = np.unique(X, axis=0, return_counts=True)  # identical transactions once, with their count
    transactions = [(tuple(np.flatnonzero(r)), int(c)) for r, c in zip(rows, row_counts)]
    freq: dict[frozenset, int] = {}

    def mine(transactions, suffix: tuple):
        header, counts = _build_tree(transactions, need)
        for item in sorted(counts, key=lambda i: (counts[i], i)):  # least frequent first
            itemset = suffix + (item,)
            freq[frozenset(itemset)] = counts[item]
            if max_len is not None and len(itemset) >= max_len:
                continue
            base = []  # conditional pattern base of `item`
            for node in header[item]:
                path, p = [], node.parent
                while p.item is not None:
                    path.append(p.item)
                    p = p.parent
                if path:
                    base.append((tuple(path), node.count))
            if base:
                mine(base, itemset)

    mine(transactions, ())
    return freq


# ---------------------------------------------------------------- rules and summaries

def itemset_table(freq: dict[frozenset, int], n: int, names: list[str]) -> pd.DataFrame:
    """One row per frequent itemset: its items, size, support count and support, plus whether it is closed (no superset
    with the same support) and maximal (no frequent superset); checking supersets with one more item is enough."""
    rows = []
    by_size = defaultdict(list)
    for s in freq:
        by_size[len(s)].append(s)
    for s, c in freq.items():
        supers = [t for t in by_size[len(s) + 1] if s < t]
        rows.append({"itemset": " + ".join(sorted(names[i] for i in s)), "size": len(s), "count": c, "support": c / n,
                     "closed": all(freq[t] < c for t in supers), "maximal": not supers})
    return pd.DataFrame(rows).sort_values(["size", "support"], ascending=[True, False]).reset_index(drop=True)


def association_rules(freq: dict[frozenset, int], n: int, names: list[str], min_confidence: float = 0.0,
                      antecedent=None, consequent=None) -> pd.DataFrame:
    """Every rule A => C (A, C disjoint, A ∪ C frequent) with confidence = support(A ∪ C) / support(A) >= `min_confidence`:
    - support: share of the transactions with A ∪ C
    - confidence: estimated P(C | A)
    - lift: confidence / support(C); > 1 = C more common given A than overall (positive association), 1 = independent
    - leverage: support(A ∪ C) - support(A) support(C)
    `antecedent` / `consequent`: optional functions of an item name (True = allowed), e.g. only diseases as consequents."""
    rows = []
    for s, c in freq.items():
        if len(s) < 2:
            continue
        items = sorted(s)
        for r in range(1, len(items)):
            for a in itertools.combinations(items, r):
                cons = tuple(i for i in items if i not in a)
                if antecedent and not all(antecedent(names[i]) for i in a):
                    continue
                if consequent and not all(consequent(names[i]) for i in cons):
                    continue
                conf = c / freq[frozenset(a)]
                if conf < min_confidence:
                    continue
                sup_c = freq[frozenset(cons)] / n
                rows.append({"antecedent": " + ".join(names[i] for i in a), "consequent": " + ".join(names[i] for i in cons),
                             "support": c / n, "count": c, "confidence": conf, "lift": conf / sup_c,
                             "leverage": c / n - freq[frozenset(a)] / n * sup_c, "size": len(items)})
    cols = ["antecedent", "consequent", "support", "count", "confidence", "lift", "leverage", "size"]
    return pd.DataFrame(rows, columns=cols).sort_values("lift", ascending=False).reset_index(drop=True)


def rule_support_on(X: np.ndarray, names: list[str], rules: pd.DataFrame) -> pd.DataFrame:
    """The same rules measured on other transactions `X` (e.g. the test x-rays): support, confidence and lift there."""
    col = {name: j for j, name in enumerate(names)}
    X = np.asarray(X, bool)
    out = []
    for a, cons in zip(rules.antecedent, rules.consequent):
        ma = np.logical_and.reduce([X[:, col[i]] for i in a.split(" + ")])
        mc = np.logical_and.reduce([X[:, col[i]] for i in cons.split(" + ")])
        both = (ma & mc).mean()
        conf = both / ma.mean() if ma.any() else np.nan
        out.append({"support": both, "confidence": conf, "lift": conf / mc.mean() if mc.any() else np.nan})
    return pd.DataFrame(out, index=rules.index)
