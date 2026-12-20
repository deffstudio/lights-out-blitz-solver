import os

_cache = {}


def _build_dim(r, c):
    mask = (1 << c) - 1
    # Map each basis vector j (0..c-1) of row 0 to its final residual on row r-1
    cols = []
    for j in range(c):
        p = 1 << j
        cur = 0
        nxt = 0
        for _ in range(r):
            cur ^= p ^ ((p << 1) & mask) ^ (p >> 1)
            nxt ^= p
            p = cur
            cur = nxt
            nxt = 0
        cols.append(p)

    # Build augmented matrix rows (c rows, each has M_row in low c bits, and basis in high c bits)
    # Actually transpose: rows[i] has bit j set iff cols[j] has bit i set.
    rows = []
    for i in range(c):
        v = 0
        for j in range(c):
            if (cols[j] >> i) & 1:
                v |= 1 << j
        rows.append(v)

    # Gauss-Jordan to find pivot_cols, rref_rhs_transform, and nullspace basis
    # Track row operations on identity matrix (bits c..2c-1)
    aug = [rows[i] | (1 << (c + i)) for i in range(c)]
    pivots = []
    pr = 0
    for col in range(c):
        sel = -1
        for row in range(pr, c):
            if (aug[row] >> col) & 1:
                sel = row
                break
        if sel == -1:
            continue
        aug[pr], aug[sel] = aug[sel], aug[pr]
        pv = aug[pr]
        for row in range(c):
            if row != pr and ((aug[row] >> col) & 1):
                aug[row] ^= pv
        pivots.append(col)
        pr += 1

    rank = len(pivots)
    # Zero rows in aug[rank:] give consistency conditions (rhs_masks)
    zero_checks = [aug[row] >> c for row in range(rank, c)]
    # Pivot rows give particular solution bits: x[pcol] = popcount(aug[idx] >> c & res) & 1
    pivot_ops = [(pivots[idx], aug[idx] >> c) for idx in range(rank)]

    # Nullspace basis
    piv_set = set(pivots)
    null_basis = []
    for free_col in range(c):
        if free_col in piv_set:
            continue
        vec = 1 << free_col
        for idx, pcol in enumerate(pivots):
            if (aug[idx] >> free_col) & 1:
                vec |= 1 << pcol
        null_basis.append(vec)

    # Gray-code deltas for iterating all 2^k nullspace combinations
    k = len(null_basis)
    deltas = []
    for step in range(1, 1 << k):
        lsb = (step & -step).bit_length() - 1
        deltas.append(null_basis[lsb])

    res = (mask, zero_checks, pivot_ops, deltas)
    _cache[(r, c)] = res
    return res


def solve_board(h, w, grid):
    # Orient so c <= r
    if w <= h:
        r, c = h, w
        rows = [int(line, 2) for line in grid]
    else:
        r, c = w, h
        rows = []
        for col in range(w):
            v = 0
            for row in range(h):
                if grid[row][col] == "1":
                    v = (v << 1) | 1
                else:
                    v <<= 1
            rows.append(v)

    dim = _cache.get((r, c))
    if dim is None:
        dim = _build_dim(r, c)
    mask, zero_checks, pivot_ops, deltas = dim

    # Chase with x0 = 0
    cur = 0
    nxt = 0
    for row_val in rows:
        p = cur
        cur = row_val ^ p ^ ((p << 1) & mask) ^ (p >> 1) ^ nxt
        nxt = p
    res = cur

    for chk in zero_checks:
        if (res & chk).bit_count() & 1:
            return -1

    x0 = 0
    for pcol, op in pivot_ops:
        if (res & op).bit_count() & 1:
            x0 |= 1 << pcol

    # Evaluate x0 (fast path when nullspace is empty, else Gray-code scan)
    p = x0
    best = p.bit_count()
    c0 = rows[0] ^ p ^ ((p << 1) & mask) ^ (p >> 1)
    c1 = p
    for idx in range(1, r):
        p = c0
        best += p.bit_count()
        c0 = rows[idx] ^ p ^ ((p << 1) & mask) ^ (p >> 1) ^ c1
        c1 = p

    if deltas:
        cur_x0 = x0
        for d in deltas:
            cur_x0 ^= d
            p = cur_x0
            cnt = p.bit_count()
            if cnt >= best:
                continue
            c0 = rows[0] ^ p ^ ((p << 1) & mask) ^ (p >> 1)
            c1 = p
            for idx in range(1, r):
                p = c0
                cnt += p.bit_count()
                if cnt >= best:
                    break
                c0 = rows[idx] ^ p ^ ((p << 1) & mask) ^ (p >> 1) ^ c1
                c1 = p
            else:
                best = cnt
    return best


def main():
    inp_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in os.listdir(inp_dir):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(inp_dir, name), "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        t = int(lines[0])
        idx = 1
        ans = []
        for _ in range(t):
            h_str, w_str = lines[idx].split()
            h, w = int(h_str), int(w_str)
            idx += 1
            ans.append(str(solve_board(h, w, lines[idx : idx + h])))
            idx += h
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write("\n".join(ans) + "\n")


if __name__ == "__main__":
    main()
