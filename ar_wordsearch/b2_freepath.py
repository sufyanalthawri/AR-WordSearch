
from typing import Dict, List, Optional, Tuple

from .config import DIRS_EN
from .t3_reading import Hit


class _TrieNode:
    __slots__ = ("kids", "word")

    def __init__(self):
        self.kids: Dict[str, "_TrieNode"] = {}
        self.word: Optional[str] = None


def search_bent(mat: List[List[str]], words: List[str],
                max_paths_per_word: Optional[int] = None, max_visits: Optional[int] = None) -> List[Hit]:
    if not mat or not mat[0]:
        return []
    R, C = len(mat), len(mat[0])
    root = _TrieNode()
    for w in words:
        if not w:
            continue
        node = root
        for ch in w:
            node = node.kids.setdefault(ch, _TrieNode())
        node.word = w

    found: Dict[str, List[List[Tuple[int, int]]]] = {w: [] for w in words}
    visits = 0

    def dfs(r: int, c: int, node: _TrieNode, path: List[Tuple[int, int]], used: set):
        nonlocal visits
        if max_visits is not None and visits >= max_visits:
            return
        nxt = node.kids.get(mat[r][c])
        if nxt is None:
            return
        visits += 1
        path.append((r, c))
        if nxt.word and (max_paths_per_word is None or len(found[nxt.word]) < max_paths_per_word):
            found[nxt.word].append(list(path))
        if nxt.kids:
            for dr, dc in DIRS_EN:
                rr, cc = r + dr, c + dc
                if 0 <= rr < R and 0 <= cc < C and (rr, cc) not in used:
                    used.add((rr, cc))
                    dfs(rr, cc, nxt, path, used)
                    used.remove((rr, cc))
        path.pop()

    for r in range(R):
        for c in range(C):
            if mat[r][c] in root.kids:
                dfs(r, c, root, [], {(r, c)})

    hits = []
    for w, paths in found.items():
        for p in paths:
            d = (p[1][0] - p[0][0], p[1][1] - p[0][1]) if len(p) >= 2 else (0, 0)
            hits.append(Hit(w, p[0], d, p, doubtful=False, bent=True))
    return hits
