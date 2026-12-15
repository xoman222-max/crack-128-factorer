"""Fast prime factorisation of up to 128 integers below 2**62.

Speed-scored entry: least CPU time wins, ties by receipt time.
The pipeline strips small factors first, then splits what remains.

Reads the single input file in $MAKEFUN_INPUT_DIR (default /input) and
writes the matching .out file in $MAKEFUN_OUTPUT_DIR (default /output).
Line 1 of the input is N; the next N lines each hold one integer.
Each output line lists that integer's prime factors in non-decreasing
order, separated by single spaces.

Method, tuned for least CPU time in pure Python:

* Small factors up to 47 are stripped with one gcd against their
  primorial instead of fifteen trial divisions.
* Primality: Miller-Rabin bases 2, 7, 61 below 2**32 (deterministic
  there), and a Baillie-PSW test (strong Miller-Rabin base 2 plus a
  strong Lucas test with Selfridge parameters) above it, which is
  deterministic for integers below 2**64.  Perfect squares are split
  by integer square root before any primality test.
* Pollard's p-1 method in stages: the exponent is lcm(1..B) for
  B = 100, 300, 1000, ...; each stage is one C-implemented pow() and
  a gcd, and the stages are checked separately so a factor is caught
  at the first stage that separates it.  The ratio constants below
  are lcm(1..B) divided by the previous stage's lcm.
* Pollard's rho with Brent's cycle search, run on batches of six
  composite numbers at once: one walk modulo the product of the six
  numbers advances all six walks together (the walk modulo the
  product reduces to each number's own walk), with a batched gcd
  every 256 steps.  Solved numbers drop out and the modulus shrinks
  to the product of the rest.  If a batch is still unsolved after
  the r = 4096 block, its numbers get the p-1 stages up to B = 5000
  and then the same rho walk resumes where it left off.
* A number whose rho walk fails (both factors collide in one step)
  is retried on its own with a different polynomial constant.
"""

import os
from math import gcd, isqrt, prod

SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
# Product of the primes up to 47.
PRIMORIAL_47 = 614889782588491410

# Pollard p-1 stage exponent ratios: lcm(1..B) / lcm(1..previous B)
# for B = 100, 300, 1000, 2000, 5000.
P_MINUS_1_RATIOS = (
    0xcce3c7d6c0f418730ed656fd0b0ed388c0,
    0x103fcfa194f067994638b153e2f3be798cda6bc46d9f00c81528dc1ab4f93c1b314afa3215c,
    0x49cd823d474bf00b19ff65153809d165bf26e9a907b486dd863cf61be9b45ec31048004caa06776dd052f52d2317392b16eb122878f1c179e7820415090fedf4b399f837d797e67d42d14b10f4a0cf329963ec12db12b8a08c6824f1f65172219b38acffd22867ed03363b0e8530f74849af2bd479afc373a2c06f22c3f2,
    0xb260c7d25a38a59a26c2f0ba2f50e4514b1a74b31db385b2a4154b3d95d4ea24683389c69f5db5acece769b1067a7238b98f857b21927ae9d42bedc55bfd5ae3650f44fb72d99160a8d06e443c747a342d0a9aff32086cadc11a3c41b6f576a10c2422737844dfc1f535cef92dda68f6923c57b4a1619d328efb8e4e5eb165a1d88a1f79b76c65813f3da06e1b45997606d585589a195684573d4c14c34be741a933a7cb467ac720a5337a19a1de461b922acf72,
    0x236a0d7ba40c2030bb36e27f4fe590a862b3bba61b06e063063efdb06c8a7722e64fd9294823f74d35f9bca0aab216c80ccce5f227d3dca171548e17934a9d6a2fbfa147cf4cd714b8e69c94046d8a2875625536d5ac984cd8cf84d00790c53f50ee3eb505bc20aad8147cbbeddad91c9448eb802c33b51b4c2f7e3e0ee7f8ef01282264f247ce09bec7560ed4702c0ba1b3f9275c57569275f1c1333adb14cc28fc34239492fca966c9c57eaa0d4171866865e80fbe2f18207f7a1eda078b271f859159c30bc643e89a93a83b62a4a9f5136285b71bb40088aa3eb974df0afe7c8349932413ab2bc61d75eae3c6b9322eacac06713bb7d949f23c46976f339859e68680c80fe2375f624ac0f03840995c538d5f661ad5fdeca7df175fe2281e6f8ddff4f449c46f5ba2526ee01e12e7e6e6ce84d9c93bcb2069cd6effd8f96bc0ef4fd83567b1d7ada730c205c8d22c5a557b7c562069e18d0d9c48cf9d62cd8c3f2f45a8a6cb708eef8ca44612eb67fc30f090821e413107801a636599407ead9243ff23b038105dc1ba338218b99645f330446a3da4015ed3d3f00d8065f4dea4baffe1c76abe000a8027c10da21a38ea1a32feda4e4763c8739ea150552d4ddc9f2f02b7ae2a5adc692266feffe488708699a905048b4efd35f9b437131f01e26e092b5fc2affef90bfbdd63a3028ae60fa3c0d8e0ea4835a5e748f86c376d18bdef9afa7df024c9ab0c8dec84ee341eb130287285003eb9adf9980c,
)

# Deterministic Miller-Rabin bases for integers below 2**64.
MR_BASES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def miller_rabin(n, bases):
    """Strong Miller-Rabin test of odd n > 2 to the given bases."""
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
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


def jacobi(a, n):
    """Jacobi symbol (a / n) for odd positive n."""
    a %= n
    result = 1
    while a:
        while a & 1 == 0:
            a >>= 1
            if n & 7 in (3, 5):
                result = -result
        a, n = n, a
        if a & 3 == 3 and n & 3 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def is_prime(n):
    """Primality of n, which is odd, above 47 and coprime to the
    primes up to 47 (the caller strips those first)."""
    if n < 2209:
        # A composite here would have a prime factor below 47.
        return True
    if n < 4294967296:
        return miller_rabin(n, (2, 7, 61))
    # Baillie-PSW: strong Miller-Rabin base 2, then a strong Lucas
    # test.  Deterministic below 2**64.
    if not miller_rabin(n, (2,)):
        return False
    # Selfridge parameters: D = 5, -7, 9, -11, ... with (D / n) = -1.
    D = 5
    while True:
        j = jacobi(D, n)
        if j == -1:
            break
        if j == 0:
            return abs(D) == n
        D = -(D + 2) if D > 0 else -(D - 2)
        if abs(D) > 10000:
            # Never reached for a non-square; fall back to the
            # deterministic seven-base test rather than loop.
            return miller_rabin(n, MR_BASES_64)
    Q = (1 - D) // 4
    # Strong Lucas test with P = 1: write n + 1 = d * 2**s, d odd,
    # and compute the Lucas pair (U_d, V_d) by the binary method.
    d = n + 1
    s = (d & -d).bit_length() - 1
    d >>= s
    U = 1
    V = 1
    Qk = Q
    for bit in bin(d)[3:]:
        U = U * V % n
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if bit == "1":
            t = U + V
            if t & 1:
                t += n
            next_U = t // 2
            t = D * U + V
            if t & 1:
                t += n
            V = t // 2
            U = next_U
            Qk = Qk * Q % n
    U %= n
    V %= n
    if U == 0 or V == 0:
        return True
    for _ in range(s - 1):
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if V == 0:
            return True
    return False


def rho_single(n, c):
    """One proper factor of composite n by Pollard-Brent rho with
    polynomial x*x + c, retrying with larger c if a walk fails."""
    while True:
        y = 2
        g = 1
        r = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r:
                ys = y
                q = 1
                lim = 256 if 256 < r - k else r - k
                i = 0
                while i + 4 <= lim:
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i += 4
                while i < lim:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i += 1
                g = gcd(q, n)
                if g != 1:
                    break
                k += 256
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
                if g > 1:
                    break
        if g < n:
            return g
        c += 1


def rho_batch(numbers, r_limit, y=2, r=1, c=1):
    """Pollard-Brent rho on several composite numbers at once.

    One walk modulo the product of the numbers advances every
    number's own walk together.  Returns (factors, active, y, r):
    factors[i] is a proper factor of numbers[i] or None, active
    lists the indices still unsolved when the walk stopped before
    the block with r > r_limit (r_limit None runs to completion),
    and (y, r) is the walk state to resume from.  A number whose
    walk failed outright is neither solved nor active.
    """
    factors = [None] * len(numbers)
    active = list(range(len(numbers)))
    modulus = prod(numbers)
    y %= modulus
    while active:
        if r_limit is not None and r > r_limit:
            break
        x = y
        for _ in range(r):
            y = (y * y + c) % modulus
        k = 0
        while k < r and active:
            ys = y
            q = 1
            lim = 256 if 256 < r - k else r - k
            i = 0
            while i + 4 <= lim:
                y = (y * y + c) % modulus
                q *= x - y
                y = (y * y + c) % modulus
                q *= x - y
                y = (y * y + c) % modulus
                q *= x - y
                y = (y * y + c) % modulus
                q = q * (x - y) % modulus
                i += 4
            while i < lim:
                y = (y * y + c) % modulus
                q = q * (x - y) % modulus
                i += 1
            k += lim
            if gcd(q, modulus) == 1:
                continue
            remove = []
            for idx in active:
                m = numbers[idx]
                g = gcd(q, m)
                if g == 1:
                    continue
                if g < m:
                    factors[idx] = g
                    remove.append(idx)
                    continue
                # Both factors collided inside this block: replay
                # the block modulo m alone to isolate the first
                # collision step.
                yy = ys % m
                xx = x % m
                found = None
                for _ in range(lim):
                    yy = (yy * yy + c) % m
                    gg = gcd(xx - yy, m)
                    if gg > 1:
                        if gg < m:
                            found = gg
                        break
                factors[idx] = found
                remove.append(idx)
            if remove:
                active = [i for i in active if i not in remove]
                if not active:
                    break
                modulus = prod(numbers[i] for i in active)
                y %= modulus
                x %= modulus
        r <<= 1
    return factors, active, y, r


def p_minus_1(task, stage_limit):
    """Run Pollard p-1 stages on task up to stage_limit.

    task is [output_index, m, stage_done, a, dead]; a holds
    2 ** lcm(1..B) mod m for the last finished stage.  Returns a
    proper factor of m, or None.  dead marks a**... == 1 (mod m),
    after which no later stage can separate a factor.
    """
    m = task[1]
    stage = task[2]
    a = task[3]
    while not task[4] and stage < stage_limit:
        a = pow(a, P_MINUS_1_RATIOS[stage], m)
        stage += 1
        g = gcd(a - 1, m)
        if g == m:
            task[4] = True
            break
        if g > 1:
            task[2] = stage
            task[3] = a
            return g
    task[2] = stage
    task[3] = a
    return None


def factor_all(numbers):
    """Prime factor list (unsorted) for each number in numbers."""
    outputs = [[] for _ in numbers]
    # Work stack of [output_index, m, p-1 stage, p-1 value, p-1 dead].
    stack = []
    for idx, n in enumerate(numbers):
        if gcd(n, PRIMORIAL_47) > 1:
            for p in SMALL_PRIMES:
                while n % p == 0:
                    outputs[idx].append(p)
                    n //= p
        if n > 1:
            stack.append([idx, n, 0, 2, False])
    while stack:
        composites = []
        while stack:
            task = stack.pop()
            idx, m = task[0], task[1]
            if m == 1:
                continue
            root = isqrt(m)
            if root * root == m and m > 2209:
                stack.append([idx, root, 0, 2, False])
                stack.append([idx, root, 0, 2, False])
                continue
            if is_prime(m):
                outputs[idx].append(m)
                continue
            if root * root == m:
                stack.append([idx, root, 0, 2, False])
                stack.append([idx, root, 0, 2, False])
                continue
            composites.append(task)
        if not composites:
            break
        # First p-1 stages (to B = 1000; fewer for small m, where
        # rho is already cheap).
        pending = []
        for task in composites:
            m = task[1]
            if m >= 1 << 40:
                stage_limit = 3
            elif m >= 1 << 32:
                stage_limit = 2
            else:
                stage_limit = 0
            g = p_minus_1(task, stage_limit)
            if g:
                stack.append([task[0], g, 0, 2, False])
                stack.append([task[0], m // g, 0, 2, False])
            else:
                pending.append(task)
        if not pending:
            continue
        # Batched rho, six numbers per walk, largest first.
        pending.sort(key=lambda task: -task[1].bit_length())
        for start in range(0, len(pending), 6):
            chunk = pending[start:start + 6]
            numbers_chunk = [task[1] for task in chunk]
            factors, active, y, r = rho_batch(numbers_chunk, 4096)
            if active:
                # Still unsolved after the r = 4096 block: these
                # have a large smallest factor, so the remaining
                # p-1 stages (to B = 5000) are worth their pow(),
                # then the same rho walk resumes.
                still = []
                for i in active:
                    g = p_minus_1(chunk[i], 5)
                    if g:
                        factors[i] = g
                    else:
                        still.append(i)
                if still:
                    sub_numbers = [numbers_chunk[i] for i in still]
                    sub_factors, _, _, _ = rho_batch(
                        sub_numbers, None, y, r)
                    for j, i in enumerate(still):
                        factors[i] = sub_factors[j]
            for task, g in zip(chunk, factors):
                if not g:
                    g = rho_single(task[1], 2)
                stack.append([task[0], g, 0, 2, False])
                stack.append([task[0], task[1] // g, 0, 2, False])
    return outputs


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = [f for f in os.listdir(in_dir) if f.endswith(".in")][0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read().split()
    count = int(data[0])
    numbers = list(map(int, data[1:1 + count]))
    # Factor each distinct value once.
    unique = list(dict.fromkeys(numbers))
    factored = factor_all(unique)
    lines = {}
    for n, factors in zip(unique, factored):
        factors.sort()
        lines[n] = " ".join(map(str, factors))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(lines[n] for n in numbers) + "\n")


if __name__ == "__main__":
    main()
