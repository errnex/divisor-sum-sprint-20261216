"""Exact sigma(X) for X < 2^62, pure Python, built for speed.

Pipeline: a base-2 Miller-Rabin pass plus the remaining deterministic
bases settle primes first; then one batch gcd against the primorial of
primes up to 30000 strips every small prime factor of every composite at
once (CRT-style, in C big-int arithmetic).  Remainders are classified by deterministic Miller-Rabin
(Sinclair bases for 64-bit, 2/7/61 below 2^32) and a perfect-square check.
Composite remainders are factored by Pollard-Brent run simultaneously on
groups of eight numbers modulo their product: one Python loop iteration
advances the rho sequence for all eight moduli at once, and a batched gcd
reveals whichever factor collided.  After a short rho budget, a staged
Pollard p-1 (exponent lcm(1..B) for B = 500..7000, again modulo the group
product, so the exponentiation runs in C) removes hard semiprimes whose
p-1 is smooth; the rest resume rho where they left off.
"""
from binascii import a2b_base64
from math import gcd, isqrt
from os import listdir

BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
PRIMORIAL = int.from_bytes(a2b_base64(
    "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"), "big")
PM1_BS = (500, 1000, 2000, 4000, 7000)
PM1_RATIOS = tuple(int.from_bytes(a2b_base64(s), "big") for s in (
    "DUdMLUtzMM/rAPOhV02Bq4IxAuyRaTxI2YRes1nA2oYJR330lZjR2DjIuzFaWt1Vuxk/T3kObsiS5HeZhv79C4zlJzo4lS7gUPHcXdpIfPgEhN0K8hZEom/RAA==",
    "BISH/ooyAeo/Ofc3rXtHc5fOVVU57BbSPjkxmv8C1tK41dsLr1qd0+otXotsWyBcM+RRFQpiydQSubGW9OtqcEs0Bzr3WqeIRSHSr7RYYNwnde9NZHO7wNJa",
    "smDH0lo4pZomwvC6L1DkUUsadLMds4WypBVLPZXU6iRoM4nGn121rOznabEGenI4uY+FeyGSeunUK+3FW/1a42UPRPty2ZFgqNBuRDx0ejQtCpr/MghsrcEaPEG29XahDCQic3hE38H1Nc75Ldpo9pI8V7ShYZ0yjvuOTl6xZaHYih95t2xlgT89oG4bRZl2BtWFWJoZVoRXPUwUw0vnQakzp8tGescgpTN6GaHeRhuSKs9y",
    "WsbgYmO5QFRrPBf7Pr/w2+HKN5g5V5GXxASsObTPMoNrG+Spr94GK5NRnQf5keB4j+hdTJqES7GmuEf/vE7vmshxuyAykmSbSmJ7iSAADLNDUAS01UZ0gzhSSlS5mI6Dm/bvaczf+cMs2OmO/+fNXE4m4P4XmNJtr3oike7D22EgWGID8DouFUUtnF2G+DZB1sjQ4DfZTm8lfVRjCh2RUdU4/5RK3OGUnXxWqEQJ0dRU715tqJcLsP8rrI/1L/3YCdxWySrjXcC9muGKgV+TDppeC18idXqQTXVNJhvTHXLbPAUfZggmKZSWbO4pTD4ZF38n7a1zumsQcTkSSU2/Rzxrxgd7jOhdROt4X+slTcJ7S1eQGrLxwjkBDslbmL/2WC1xzGhBDd5GYMHT4v2okrrDQ+6Q6uzg0OSzmZl7BI7P16MJH8zNRsICi2xtktLewKrVIfDmbEt6HIsyoifHUU6CP6+4/xM2",
    "sYXmLAwFtLr1XJDBC6OVEMKr5TtTkPJyhSv0E7BdFfU1/9b7XMme4RmjFi0LTz8nnCF5ubEXMtPJWXBnv9VbY6y2e9k05PiuTH1BBNoIpfCoOg/dL9oCqUMD3QQcOIFuAnw22mlrJ2y8xNHTfkbKbXQwKe5OUckR+hlGKTaoivrE+cYqPB3tZdxqgY5fzP5O6dIWtbBl1Aypk1AEzVJv7B4M2Ps0liIeeAdC0a5v4uHgSWpfFy5YwNvWBJgys2eJaLEuI+cqu09nhmBakjN1OYjLTVVMDyubcdOgQoBt5dcBg1qy2/y6Ho3qVGgDW3IchVBiaA6ZIl32AkEveqTqSrheHnbsAjwWmartMiYB64NcKVP3hPgfubVUDUtaZBDN3JBIIvmR0ibFtbWEEiL2kOiWbIu6MJvtcL2NoncTmMk8XW0qOpBfOoPEtbS6AAp1O8AWMnIDw5d4dimSR7Oh0cwNcrQcoV1PwWtumLIQ3ly1W5YWxPpDWrOP4AQ4VMbNLkHcAmKD4eojAIa+zo4GTJ+lKrLFndH0t1r3yHhNhQ3O0A/hH1zp7VCntwJ1OpswLZ03CiPRu8OfYd5GozfQvZlBl458FH9gL1htQasON8c5WDUMZnPmR4l/God/dAJKP/WwPSaKC023yDdatLfBAlupas3Ha2dUHkPcYCHg4fTOV4P5KCE7hY7MRhDdN3n2UPGEDr2Mh7i6BEotw4qp4zclOH4=",
))
GROUP = 8
BATCH = 64
RHO_BUDGET_R = 512
PM1_MIN_BITS = 48


def mr(n, skip_first=False):
    """Deterministic Miller-Rabin for n < 2^64."""
    if n < 2:
        return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    bases = (2, 7, 61) if n < 4294967296 else BASES
    for a in bases[1:] if skip_first else bases:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def passes_base2(n):
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    x = pow(2, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def sieve_primes(bound):
    bs = bytearray(b"\x01") * (bound + 1)
    bs[0:2] = b"\x00\x00"
    for i in range(2, int(bound ** 0.5) + 1):
        if bs[i]:
            bs[i * i::i] = b"\x00" * len(bs[i * i::i])
    return [i for i in range(bound + 1) if bs[i]]


def prod_tree(parts):
    lvl = parts[:]
    while len(lvl) > 1:
        lvl = [lvl[i] * lvl[i + 1] if i + 1 < len(lvl) else lvl[i]
               for i in range(0, len(lvl), 2)]
    return lvl[0] if lvl else 1


def classify_root(r, mult, owner, fac, leftover):
    if mr(r):
        f = fac[owner]
        f[r] = f.get(r, 0) + mult
        return
    r2 = isqrt(r)
    if r2 * r2 == r:
        classify_root(r2, 2 * mult, owner, fac, leftover)
    else:
        leftover.append([r, mult, owner])


def classify(m, mult, owner, fac, work, leftover):
    if m == 1:
        return
    if mr(m):
        f = fac[owner]
        f[m] = f.get(m, 0) + mult
        return
    r = isqrt(m)
    if r * r == m:
        classify_root(r, 2 * mult, owner, fac, leftover)
    else:
        work.append([m, mult, owner])


def split(item, d, fac, leftover):
    m, mult, owner = item
    for part in (d, m // d):
        if part == 1:
            continue
        if mr(part):
            f = fac[owner]
            f[part] = f.get(part, 0) + mult
        else:
            r = isqrt(part)
            if r * r == part:
                classify_root(r, 2 * mult, owner, fac, leftover)
            else:
                leftover.append([part, mult, owner])


def rho_one(n, c=3):
    """Plain Pollard-Brent for a single composite n (fallback path)."""
    if n % 2 == 0:
        return 2
    while True:
        y = 2
        r = 1
        g = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                q = 1
                for _ in range(min(32, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 32
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def new_state(items):
    n_prod = 1
    for it in items:
        n_prod *= it[0]
    return {"items": items[:], "N": n_prod, "y": 2, "x": 2, "r": 1, "c": 3}


def remove_solved(st, solved, fac, leftover):
    remaining = []
    for it in st["items"]:
        if id(it) in solved:
            split(it, solved[id(it)], fac, leftover)
        else:
            remaining.append(it)
    st["items"] = remaining
    if remaining:
        n_prod = 1
        for it in remaining:
            n_prod *= it[0]
        st["N"] = n_prod
        st["y"] %= n_prod
        st["x"] %= n_prod
    else:
        st["N"] = 1


def rho_run(st, fac, leftover, r_limit=None):
    """Brent rho modulo the product of the group's remaining numbers."""
    while st["items"]:
        if r_limit is not None and st["r"] > r_limit:
            return
        n_prod = st["N"]
        c = st["c"]
        r = st["r"]
        y = st["y"]
        x = y
        st["x"] = x
        for _ in range(r):
            y = (y * y + c) % n_prod
        st["y"] = y
        k = 0
        while k < r and st["items"]:
            ys = y
            take = BATCH if BATCH < r - k else r - k
            q = 1
            for _ in range(take):
                y = (y * y + c) % n_prod
                q = q * (x - y) % n_prod
            st["y"] = y
            k += take
            g = gcd(q, n_prod)
            if g == 1:
                continue
            solved = {}
            traps = []
            for it in st["items"]:
                d = gcd(g, it[0])
                if 1 < d < it[0]:
                    solved[id(it)] = d
                elif d == it[0]:
                    yy = ys
                    found = None
                    for _ in range(take):
                        yy = (yy * yy + c) % n_prod
                        dd = gcd(x - yy, it[0])
                        if 1 < dd < it[0]:
                            found = dd
                            break
                    if found:
                        solved[id(it)] = found
                    else:
                        traps.append(it)
            for it in traps:
                solved[id(it)] = rho_one(it[0], c=c + 1)
            if solved:
                remove_solved(st, solved, fac, leftover)
                if not st["items"]:
                    return
                n_prod = st["N"]
                y = st["y"]
                x = st["x"]
        st["r"] = r << 1


def pm1_isolate(n, bound):
    """Both factors of n revealed at once: replay prime-power chunks."""
    parts = []
    for p in sieve_primes(bound):
        q = p
        while q * p <= bound:
            q *= p
        parts.append((q, p))
    parts.sort(reverse=True)
    for base in (2, 3, 5, 7, 11):
        a = base
        for q, p in parts:
            prev = a
            a = pow(a, q, n)
            d = gcd(a - 1, n)
            if 1 < d < n:
                return d
            if d == n:
                aa = prev
                while True:
                    aa = pow(aa, p, n)
                    dd = gcd(aa - 1, n)
                    if 1 < dd < n:
                        return dd
                    if dd == n or aa == a:
                        break
                break
    return None


def pm1_stage(st, fac, leftover):
    """Staged Pollard p-1 modulo the product of eligible group members."""
    eligible = [it for it in st["items"]
                if it[0].bit_length() >= PM1_MIN_BITS]
    if not eligible:
        return
    n_prod = 1
    for it in eligible:
        n_prod *= it[0]
    a = 2
    for si, ratio in enumerate(PM1_RATIOS):
        if not eligible:
            return
        a = pow(a, ratio, n_prod)
        g = gcd(a - 1, n_prod)
        if g == 1:
            continue
        solved = {}
        traps = []
        for it in eligible:
            d = gcd(g, it[0])
            if 1 < d < it[0]:
                solved[id(it)] = d
            elif d == it[0]:
                dd = pm1_isolate(it[0], PM1_BS[si])
                if dd:
                    solved[id(it)] = dd
                else:
                    traps.append(it)
        if traps:
            eligible = [it for it in eligible if it not in traps]
            if eligible:
                n_prod = 1
                for it in eligible:
                    n_prod *= it[0]
                a %= n_prod
        if solved:
            eligible = [it for it in eligible if id(it) not in solved]
            remove_solved(st, solved, fac, leftover)
            if eligible:
                n_prod = 1
                for it in eligible:
                    n_prod *= it[0]
                a %= n_prod


def solve_all(vals):
    uniq = list(dict.fromkeys(vals))
    fac = {v: {} for v in uniq}
    work = []
    leftover = []
    big = []
    for v in uniq:
        if v <= 1:
            continue
        if v % 2 == 1 and passes_base2(v) and mr(v, skip_first=True):
            fac[v][v] = 1
        else:
            big.append(v)
    if big:
        n_prod = prod_tree(big)
        g = gcd(PRIMORIAL % n_prod, n_prod)
        primes1000 = sieve_primes(1000)
        for v in big:
            m = v
            f = fac[v]
            d = gcd(g, v)
            if d > 1:
                dd = d
                for p in primes1000:
                    if dd == 1:
                        break
                    if dd % p == 0:
                        e = 0
                        while m % p == 0:
                            m //= p
                            e += 1
                        f[p] = f.get(p, 0) + e
                        dd //= p
                stack = [dd] if dd > 1 else []
                while stack:
                    x = stack.pop()
                    if x == 1:
                        continue
                    if mr(x):
                        e = 0
                        while m % x == 0:
                            m //= x
                            e += 1
                        f[x] = f.get(x, 0) + e
                    else:
                        div = rho_one(x)
                        stack.append(div)
                        stack.append(x // div)
            if m > 1:
                classify(m, 1, v, fac, work, leftover)
    work.sort(key=lambda w: -w[0])
    states = [new_state(work[i:i + GROUP])
              for i in range(0, len(work), GROUP)]
    for st in states:
        rho_run(st, fac, leftover, r_limit=RHO_BUDGET_R)
    for st in states:
        if st["items"]:
            pm1_stage(st, fac, leftover)
    for st in states:
        if st["items"]:
            rho_run(st, fac, leftover)
    while leftover:
        items = leftover
        leftover = []
        items.sort(key=lambda w: -w[0])
        for i in range(0, len(items), GROUP):
            rho_run(new_state(items[i:i + GROUP]), fac, leftover)
    out = {}
    for v in uniq:
        ans = 1
        for p, e in fac[v].items():
            ans *= (p ** (e + 1) - 1) // (p - 1)
        out[v] = ans
    return [out[v] for v in vals]


def main():
    try:
        names = [n for n in listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
    else:
        import sys
        data = sys.stdin.buffer.read()
        name = None
    nums = list(map(int, data.split()))
    if not nums:
        return
    vals = nums[1:1 + nums[0]]
    text = "\n".join(map(str, solve_all(vals))) + "\n"
    if name is not None:
        with open("/output/" + name[:-3] + ".out", "w") as fh:
            fh.write(text)
    else:
        import sys
        sys.stdout.write(text)


main()
