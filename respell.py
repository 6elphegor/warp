#!/usr/bin/env python3
"""Respelling: meaning-preserving rewrites into the erased syntax.

The generators sample semantic space: backward mode always checks
against a known goal, and forward mode only combines inferable entries,
so neither ever *needs* the checkable-but-erased spellings human
programs are full of -- ascriptions, single-use lets, redexes headed by
ascribed lambdas. Those spellings never survive readback (`the` and
`let` are erased at evaluation), so they cannot be reached by searching
semantic space harder; they are alternative spellings of terms already
generated. This module introduces them by rewriting. Every rewrite is
meaning-preserving by construction -- the term's value is unchanged --
and the result is re-checked by the kernel against the original goal,
which remains the sole authority on every emitted pair.

Rewrites (a site `s` must be closed over the scope's globals and
inferable there; G is the goal as a term, T is infer(s)):

    the-root   e       ->  (the G e)
    the-in     C[s]    ->  C[(the T s)]
    let        C[s]    ->  (let (x s) C[x])                single use
    beta       C[s]    ->  ((the (pi (x T) G) (lam (x) C[x])) s)

`let` and `beta` are beta-expansions: the same program at a longer
spelling. Respelled corpora deliberately step off the DL prior's
support -- that is the point; the prior prices spellings, and these are
the spellings the generators' normal forms never pay for. `mu`
interiors are never rewritten: datatypes are generative, so a rewritten
declaration would be a *different* type, not a respelling.
"""

from kernel import (check, infer, quote, TypeErr, OutOfFuel, desc_fvs)

CHILDREN = {'pi': (2, 3), 'lam': (2,), 'app': (1, 2),
            'let': (2, 3), 'the': (1, 2), 'elim': (1, 2)}


def sites(t, path=()):
    """(path, subterm) for every term position, root included; a path
    step is a tuple index, (2, i) into con args, or (3, tag) into elim
    cases. `mu` interiors are skipped."""
    yield path, t
    tag = t[0]
    for i in CHILDREN.get(tag, ()):
        yield from sites(t[i], path + (i,))
    if tag in ('con', 'con*'):
        for i, a in enumerate(t[2]):
            yield from sites(a, path + ((2, i),))
    if tag == 'elim':
        for cn, c in t[3].items():
            yield from sites(c, path + ((3, cn),))


def replace_at(t, path, new):
    if not path:
        return new
    step, rest = path[0], path[1:]
    if isinstance(step, int):
        return t[:step] + (replace_at(t[step], rest, new),) + t[step + 1:]
    i, k = step
    if i == 2:
        args = list(t[2])
        args[k] = replace_at(args[k], rest, new)
        return t[:2] + (args,)
    cases = dict(t[3])
    cases[k] = replace_at(cases[k], rest, new)
    return t[:3] + (cases,)


def free_vars(t):
    tag = t[0]
    if tag == 'var':
        return {t[1]}
    if tag == 'u':
        return set()
    if tag in ('pi', 'let'):
        return free_vars(t[2]) | (free_vars(t[3]) - {t[1]})
    if tag == 'lam':
        return free_vars(t[2]) - {t[1]}
    if tag in ('app', 'the'):
        return free_vars(t[1]) | free_vars(t[2])
    if tag in ('con', 'con*'):
        return set().union(*(free_vars(a) for a in t[2]), set())
    if tag == 'elim':
        return (free_vars(t[1]) | free_vars(t[2])
                | set().union(*(free_vars(c) for c in t[3].values()),
                              set()))
    if tag == 'mu':
        return set(desc_fvs(t[1]))
    raise TypeErr(f'free_vars: {tag}')


def names_in(t):
    """Every name in t -- free, bound, or referenced by a desc -- so a
    fresh binder can never capture."""
    ns = set()
    for _, s in sites(t):
        if s[0] == 'var':
            ns.add(s[1])
        elif s[0] in ('pi', 'lam', 'let'):
            ns.add(s[1])
        elif s[0] == 'mu':
            ns |= set(desc_fvs(s[1]))
    return ns


def infer_closed(sc, s):
    """s's inferred type value, if s is closed over the scope's globals
    and infers there; else None. Site selection only -- the re-check in
    respell() is the authority."""
    if s[0] == 'the':
        return None
    if not free_vars(s) <= sc.ctx.keys():
        return None
    try:
        tv, _ = infer(sc.ctx, sc.env, sc.l, s)
        return tv
    except (TypeErr, OutOfFuel, RecursionError):
        return None


def fresh(sc, *ts):
    used = set(sc.ctx)
    for t in ts:
        used |= names_in(t)
    i = 0
    while f'w{i}' in used:
        i += 1
    return f'w{i}'


# -- the rewrites; each returns a candidate term or None -------------------

def rw_the_root(sc, t, goalT, rng, cands):
    return None if t[0] == 'the' else ('the', goalT, t)


def rw_the_in(sc, t, goalT, rng, cands):
    if not cands:
        return None
    path, s, tv = rng.choice(cands)
    try:
        T = quote(tv, sc.l, sc.names)
    except (TypeErr, OutOfFuel):
        return None
    return replace_at(t, path, ('the', T, s))


def rw_let(sc, t, goalT, rng, cands):
    picks = [c for c in cands if c[1][0] != 'var']
    if not picks:
        return None
    path, s, _ = rng.choice(picks)
    x = fresh(sc, t, goalT)
    return ('let', x, s, replace_at(t, path, ('var', x)))


def rw_beta(sc, t, goalT, rng, cands):
    picks = [c for c in cands if c[1][0] != 'var']
    if not picks:
        return None
    path, s, tv = rng.choice(picks)
    try:
        T = quote(tv, sc.l, sc.names)
    except (TypeErr, OutOfFuel):
        return None
    x = fresh(sc, t, goalT)
    b = replace_at(t, path, ('var', x))
    return ('app', ('the', ('pi', x, T, goalT), ('lam', x, b)), s)


REWRITES = (('the-root', rw_the_root, 1.0), ('the-in', rw_the_in, 1.4),
            ('let', rw_let, 1.0), ('beta', rw_beta, 1.0))


def respell(sc, t, goalV, rng, kind=None, tries=8):
    """A re-spelled t, kernel-checked at goalV: (term, elaborated) or
    None. kind forces one rewrite ('the-root', 'the-in', 'let',
    'beta'); by default one is drawn by weight."""
    try:
        goalT = quote(goalV, sc.l, sc.names)
    except (TypeErr, OutOfFuel):
        return None
    cands = [(path, s, tv) for path, s in sites(t)
             for tv in [infer_closed(sc, s)] if tv is not None]
    rws = [(fn, w) for nm, fn, w in REWRITES if kind in (None, nm)]
    if not rws:
        raise ValueError(f'respell: unknown kind {kind!r}')
    fns, ws = zip(*rws)
    for _ in range(tries):
        nt = rng.choices(fns, weights=ws)[0](sc, t, goalT, rng, cands)
        if nt is None:
            continue
        try:
            et = check(sc.ctx, sc.env, sc.l, nt, goalV)
        except (TypeErr, OutOfFuel, RecursionError):
            continue
        return nt, et
    return None
