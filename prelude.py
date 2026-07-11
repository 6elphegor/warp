#!/usr/bin/env python3
"""Warp prelude: everything here is a library definition over the kernel.
The kernel's only type formers are Pi, universes, and mu; Unit, Empty,
Bool, Nat, Sigma, Id, List, Vec, Fin are data declarations, and add,
mul, sym, exfalso, append are eliminator programs. Id's J is literally
its generic induction principle."""

from kernel import (check, infer, infer_type, eval_, conv, quote,
                    to_str, TypeErr)


def V(x):
    return ('var', x)


def ap(f, *args):
    t = f if isinstance(f, tuple) else V(f)
    for a in args:
        t = ('app', t, a)
    return t


def lam(params, body):
    for p in reversed(params.split()):
        body = ('lam', p, body)
    return body


def pi(binders, body):
    """pi([('A', U0), ('a', V('A'))], ...)"""
    for x, T in reversed(binders):
        body = ('pi', x, T, body)
    return body


def let_(x, v, b):
    return ('let', x, v, b)


def arrow(*ts):
    body = ts[-1]
    for T in reversed(ts[:-1]):
        body = ('pi', '_', T, body)
    return body


U0 = ('u', 0)

CTX = {}   # name -> type value
ENV = {}   # name -> value
DEFS = []  # (name, type term, elaborated term) in definition order


def define(name, ty, tm):
    _, ety = infer_type(CTX, ENV, 0, ty)
    tv = eval_(ety, ENV)
    etm = check(CTX, ENV, 0, tm, tv)
    CTX[name] = tv
    ENV[name] = eval_(etm, dict(ENV))
    DEFS.append((name, ety, etm))


def postulate(name, ty):
    """An axiom: a name with a type and no definition. Its value is a
    stuck neutral, so it computes nothing — enumeration over postulated
    signatures produces free-algebra syntax trees, and postulated
    equalities enter proofs as constructors without computation rules
    (breaking canonicity for the goals that use them, which is the
    per-dataset trade LANGUAGE.md prescribes)."""
    _, ety = infer_type(CTX, ENV, 0, ty)
    CTX[name] = eval_(ety, ENV)
    ENV[name] = ('VNe', ('free', name), ())
    DEFS.append((name, ety, None))


def data(name, indices, cons):
    return ('mu', {'name': name, 'indices': indices, 'cons': cons})


def nat(n):
    t = ('con', 'zero', [])
    for _ in range(n):
        t = ('con', 'suc', [t])
    return t


def elim(scrut, motive, cases, level=0):
    return ('elim', level, scrut, motive, cases)


# --- ground zero: finite types ---------------------------------------------

define('Unit', U0, data('Unit', [], [('tt', [], [])]))
define('Empty', U0, data('Empty', [], []))
define('Bool', U0, data('Bool', [], [('true', [], []), ('false', [], [])]))

# ex falso quodlibet: the eliminator of Empty has no cases to supply
define('exfalso',
       pi([('A', U0), ('e', V('Empty'))], V('A')),
       lam('A e', elim(V('e'), lam('_x', V('A')), {})))

define('not', arrow(V('Bool'), V('Bool')),
       lam('b', elim(V('b'), lam('_x', V('Bool')),
                     {'true': ('con', 'false', []),
                      'false': ('con', 'true', [])})))

# --- Nat and its arithmetic -------------------------------------------------

define('Nat', U0,
       data('Nat', [], [('zero', [], []),
                        ('suc', [('rec', 'n', [])], [])]))

define('add', arrow(V('Nat'), V('Nat'), V('Nat')),
       lam('m n', elim(V('m'), lam('_x', V('Nat')),
                       {'zero': V('n'),
                        'suc': lam('k ih', ('con', 'suc', [V('ih')]))})))

define('mul', arrow(V('Nat'), V('Nat'), V('Nat')),
       lam('m n', elim(V('m'), lam('_x', V('Nat')),
                       {'zero': nat(0),
                        'suc': lam('k ih', ap('add', V('n'), V('ih')))})))

# leq recurses on m with motive Nat -> Bool: the suc case peels n and
# defers to the induction hypothesis, so leq (suc k) (suc j) = leq k j.
define('leq', arrow(V('Nat'), V('Nat'), V('Bool')),
       lam('m', elim(V('m'), lam('_x', arrow(V('Nat'), V('Bool'))),
                     {'zero': lam('n', ('con', 'true', [])),
                      'suc': lam('k ih n',
                                 elim(V('n'), lam('_x', V('Bool')),
                                      {'zero': ('con', 'false', []),
                                       'suc': lam('j _ih',
                                                  ap('ih', V('j')))}))})))

# --- Sigma and Id: pairs and equality are data declarations ----------------

define('Sig',
       pi([('A', U0), ('B', arrow(V('A'), U0))], U0),
       lam('A B', data('Sig', [],
                       [('pair', [('arg', 'a', V('A')),
                                  ('arg', 'b', ap('B', V('a')))], [])])))

define('fst',
       pi([('A', U0), ('B', arrow(V('A'), U0)),
           ('p', ap('Sig', V('A'), V('B')))], V('A')),
       lam('A B p', elim(V('p'), lam('_x', V('A')),
                         {'pair': lam('a b', V('a'))})))

# Id A a : A -> U0. Its only constructor targets index a, so refl checks
# exactly at definitionally equal endpoints, and elim *is* J.
define('Id',
       pi([('A', U0), ('a', V('A'))], arrow(V('A'), U0)),
       lam('A a', data('Id', [('b', V('A'))],
                       [('refl', [], [V('a')])])))

define('sym',
       pi([('A', U0), ('a', V('A')), ('b', V('A')),
           ('p', ap('Id', V('A'), V('a'), V('b')))],
          ap('Id', V('A'), V('b'), V('a'))),
       lam('A a b p',
           elim(V('p'), lam('b2 _q', ap('Id', V('A'), V('b2'), V('a'))),
                {'refl': ('con', 'refl', [])})))

define('trans',
       pi([('A', U0), ('a', V('A')), ('b', V('A')), ('c', V('A')),
           ('p', ap('Id', V('A'), V('a'), V('b'))),
           ('q', ap('Id', V('A'), V('b'), V('c')))],
          ap('Id', V('A'), V('a'), V('c'))),
       lam('A a b c p q',
           elim(V('q'), lam('c2 _r', ap('Id', V('A'), V('a'), V('c2'))),
                {'refl': V('p')})))

define('cong',
       pi([('A', U0), ('B', U0), ('f', arrow(V('A'), V('B'))),
           ('a', V('A')), ('b', V('A')),
           ('p', ap('Id', V('A'), V('a'), V('b')))],
          ap('Id', V('B'), ap('f', V('a')), ap('f', V('b')))),
       lam('A B f a b p',
           elim(V('p'),
                lam('b2 _q',
                    ap('Id', V('B'), ap('f', V('a')), ap('f', V('b2')))),
                {'refl': ('con', 'refl', [])})))

# --- Containers: List, Vec, Fin ---------------------------------------------

define('List', arrow(U0, U0),
       lam('A', data('List', [],
                     [('nil', [], []),
                      ('cons', [('arg', 'x', V('A')),
                                ('rec', 'xs', [])], [])])))

define('Vec', arrow(U0, V('Nat'), U0),
       lam('A', data('Vec', [('n', V('Nat'))],
                     [('nil', [], [nat(0)]),
                      ('cons', [('arg', 'm', V('Nat')),
                                ('arg', 'x', V('A')),
                                ('rec', 'xs', [V('m')])],
                       [('con', 'suc', [V('m')])])])))

define('Fin', arrow(V('Nat'), U0),
       data('Fin', [('n', V('Nat'))],
            [('fz', [('arg', 'm', V('Nat'))], [('con', 'suc', [V('m')])]),
             ('fs', [('arg', 'm', V('Nat')),
                     ('rec', 'i', [V('m')])],
              [('con', 'suc', [V('m')])])]))

# append: the motive computes its return index -- Vec A (add m n) -- and
# both cases typecheck by definitional arithmetic (add zero n = n,
# add (suc m) n = suc (add m n)).
define('append',
       pi([('A', U0), ('m', V('Nat')), ('n', V('Nat')),
           ('xs', ap('Vec', V('A'), V('m'))),
           ('ys', ap('Vec', V('A'), V('n')))],
          ap('Vec', V('A'), ap('add', V('m'), V('n')))),
       lam('A m n xs ys',
           elim(V('xs'),
                lam('m2 _v', ap('Vec', V('A'), ap('add', V('m2'), V('n')))),
                {'nil': V('ys'),
                 'cons': lam('m2 x xs2 ih',
                             ('con', 'cons',
                              [ap('add', V('m2'), V('n')), V('x'),
                               V('ih')]))})))


# Register named datatypes so readback prints them by name (their descs
# are generative; a structural copy would be a different type).
from kernel import register_data  # noqa: E402

for _name, _ty, _etm in DEFS:
    if _etm is None:
        continue
    _t, _params = _etm, []
    while _t[0] == 'lam':
        _params.append(_t[1])
        _t = _t[2]
    if _t[0] == 'mu':
        register_data(_t[1], _name, _params)


def check_top(term, goal_term):
    """Check a closed-over-prelude term against a type term."""
    _, ety = infer_type(CTX, ENV, 0, goal_term)
    return check(CTX, ENV, 0, term, eval_(ety, ENV))


def eval_top(term):
    return eval_(term, ENV)


def norm_top(term, goal_term):
    et = check_top(term, goal_term)
    return quote(eval_top(et), 0)
