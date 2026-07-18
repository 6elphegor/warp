#!/usr/bin/env python3
"""Type-directed sampler and enumerator for Warp (see LANGUAGE.md).

Any type is a goal. At a datatype goal the productions are its
constructors (read off the declaration), variables, eliminations, and
application spines -- a finite syntactic choice, so first-order data
goals like (-> Nat Nat) are cheap. At an Id or Sig goal the same
machinery is proof search: indexed constructors are generated and their
result indices checked definitionally (generate-and-check), so theorem
goals are exactly as slow as they deserve to be. At a universe goal the
sampler emits *types*, including fresh data declarations -- datatype
declarations are terms, so the MDL prior extends to them. Declaration
parts are themselves sampled through the term sampler (indexed
families, indexed rec fields, dependent fields, result indices);
an indexed family types at index -> U0, so it arrives applied to
sampled indices.

Eliminations carry real dependent motives. Candidate motives are
synthesized by abstracting occurrences of the scrutinee and its indices
out of the goal (the classic generalize-then-induct move; the only
information is the occurrence subset, so these are charged one node),
and at larger sizes arbitrary motives are enumerated at the motive type
and charged their full size. Enumeration is therefore genuine proof
enumeration: sym and trans are discovered from bare goals, and
induction proofs are found with their motives synthesized.

Forward mode inverts the direction: instead of searching for
inhabitants of a given goal, a table of (term, type) pairs is grown by
moves that only combine entries already known well-typed --
application, constructor application, binder discharge from hypothesis
sub-tables, elimination -- and every move reads its result type off
the construction. Work is proportional to pairs produced rather than
to a search that may fail, so every Id-typed pair is a theorem arriving
with its proof attached. The trade is conditioning: the types fall out
rather than being chosen (--goal and --theorems filter the stream).

    --enumerate N   first N inhabitants in description-length order
    --samples N     random inhabitants under a geometric DL prior
    --goal U0 --samples K --inhabit J   sample types, then inhabit them
    --forward N     first N (type, term) pairs grown in the infer
                    direction, ordered by joint DL (1 + |type| + |term|)
    --forward-samples N   random forward walk; every landed move is a
                    new labeled pair
    --respell P     sampled modes: probability a pair is re-spelled
                    through the erased syntax -- ascriptions, single-use
                    lets, redexes under ascribed lambdas (respell.py) --
                    and kernel re-checked before printing

Description length is one node per construct (count_nodes in kernel.py);
numerals are constructor trees and cost what unary costs -- positional
representations are user-definable datatypes, so representation price
is a modelling choice, not a kernel stipulation. Sharing enters the
prior through let: a repeated subterm can be bound once and referenced,
moving the measure from tree size toward program (DAG) size. Generated
lets are maximal-sharing forms only -- the bound value is a
non-variable inferable term and the variable is used at least twice --
so the spellings a let shares with plain enumeration are never emitted.
"""

import argparse
import random
import sys
from collections import namedtuple

from kernel import (check, infer, infer_type, eval_, vapp, vapps, capply,
                    conv, quote, to_str, count_nodes, case_type, mu_parts,
                    vvar, TypeErr, OutOfFuel, set_fuel,
                    register_data, DATA_REGISTRY, desc_fvs)
import prelude
from prelude import nat
from respell import respell

set_fuel(10 ** 9)


class Fail(Exception):
    pass


class Exhausted(Exception):
    """Per-attempt step budget spent. Deliberately not caught by the
    retry loops inside sample_at, so one hopeless descent (e.g. an
    indexed family whose result indices keep failing conv after full
    field construction) aborts the whole attempt instead of cascading
    8-way retries at every recursion level."""


STEPS = [10 ** 9]


def safe_conv(a, b, l):
    try:
        return conv(a, b, l)
    except (TypeErr, OutOfFuel):
        return False


class Scope:
    """Local variables (name, type value) over the prelude globals.
    `defs` are let-bound locals: unlike `bind`, their env entry is a
    real value, so they must enter the signature by *definition* — two
    scopes with same-typed lets of different values enumerate
    differently."""

    def __init__(self, vars_, ctx, env, names, defs=()):
        self.vars = vars_
        self.ctx = ctx
        self.env = env
        self.names = names
        self.defs = defs
        self._sig = None

    @property
    def l(self):
        return len(self.names)

    @property
    def sig(self):
        if self._sig is None:
            self._sig = tuple(
                (nm, to_str(quote(tv, self.l, self.names)))
                for nm, tv in self.vars) + tuple(
                (nm, to_str(quote(vv, self.l, self.names)))
                for nm, vv in self.defs)
        return self._sig

    def bind(self, nm, tv):
        v = vvar(self.l)
        return Scope(self.vars + [(nm, tv)], {**self.ctx, nm: tv},
                     {**self.env, nm: v}, self.names + [nm],
                     self.defs), v

    def bind_def(self, nm, tv, vv):
        """Bind nm transparently to the value vv (no fresh level)."""
        return Scope(self.vars + [(nm, tv)], {**self.ctx, nm: tv},
                     {**self.env, nm: vv}, self.names,
                     self.defs + ((nm, vv),))


def root_scope(use):
    ctx, env = dict(prelude.CTX), dict(prelude.ENV)
    vars_ = [(nm, prelude.CTX[nm]) for nm in use]
    return Scope(vars_, ctx, env, [])


# ---------------------------------------------------------------------------
# Goal-local datatypes. Datatypes are generative and readback of an
# unregistered desc is a structural copy — a *different* type once
# re-elaborated — so motive synthesis, which round-trips the goal through
# quote/eval, could never target a datatype declared in the goal itself.
# Hoisting each desc to a root-scope name and registering it makes
# readback identity-preserving, exactly as the prelude does for its own
# types. Only descs closed over the root scope can be hoisted; the rest
# are skipped and simply keep the old behavior (no eliminations into
# them). Hoisted names enter ctx/env for checking and printing but not
# sc.vars, so they never become generator productions.
# ---------------------------------------------------------------------------

def hoist_desc(sc, d, hint=None):
    if id(d) in DATA_REGISTRY or not desc_fvs(d) <= sc.env.keys():
        return
    nm = hint or d.get('name') or 'T'
    while nm in sc.ctx:
        nm += "'"
    try:
        T, _ = infer(sc.ctx, sc.env, sc.l, ('mu', d))
    except (TypeErr, OutOfFuel):
        return
    sc.ctx[nm] = T
    sc.env[nm] = eval_(('mu', d), sc.env)
    register_data(d, nm, [])


def register_local_data(t, sc, hint=None):
    """Hoist every data declaration in the elaborated term t, walking in
    binding order so a desc may reference earlier let-bound ones."""
    if not isinstance(t, tuple):
        return
    tag = t[0]
    if tag == 'let' and isinstance(t[2], tuple) and t[2][0] == 'mu':
        register_local_data(t[2], sc, hint=t[1])
        register_local_data(t[3], sc)
        return
    if tag == 'mu':
        hoist_desc(sc, t[1], hint)
        d = t[1]
        for _nm, T in d['indices']:
            register_local_data(T, sc)
        for _tag, fields, res in d['cons']:
            for f in fields:
                for s in (f[2] if f[0] == 'rec' else [f[2]]):
                    register_local_data(s, sc)
            for r in res:
                register_local_data(r, sc)
        return
    for sub in t[1:]:
        if isinstance(sub, tuple):
            register_local_data(sub, sc)
        elif isinstance(sub, list):
            for s in sub:
                register_local_data(s, sc)
        elif isinstance(sub, dict):
            for s in sub.values():
                register_local_data(s, sc)


def eval_arg(sc, a, tv):
    """Check a candidate term against its type and evaluate it."""
    ea = check(sc.ctx, sc.env, sc.l, a, tv)
    return eval_(ea, sc.env)


def is_data(tv):
    return tv[0] == 'VMu' and len(tv[3]) == len(tv[1]['indices'])


def goal_level(sc, goal):
    try:
        lv, _ = infer_type(sc.ctx, sc.env, sc.l,
                           quote(goal, sc.l, sc.names))
        return lv
    except (TypeErr, OutOfFuel):
        return 0


# ---------------------------------------------------------------------------
# Motive synthesis. A motive candidate is the goal with some subset of
# {occurrences of each index value, occurrences of the scrutinee}
# abstracted; the empty subset is the constant motive. The subset is the
# only information (the rest is the goal, already paid for), so these
# candidates are charged one node.
# ---------------------------------------------------------------------------

def replace_sub(t, pairs):
    for s, nm in pairs:
        if t == s:
            return ('var', nm)
    tag = t[0]
    if tag in ('var', 'u'):
        return t
    if tag == 'pi':
        return ('pi', t[1], replace_sub(t[2], pairs),
                replace_sub(t[3], pairs))
    if tag == 'lam':
        return ('lam', t[1], replace_sub(t[2], pairs))
    if tag == 'app':
        return ('app', replace_sub(t[1], pairs), replace_sub(t[2], pairs))
    if tag == 'let':
        return ('let', t[1], replace_sub(t[2], pairs),
                replace_sub(t[3], pairs))
    if tag == 'the':
        return ('the', replace_sub(t[1], pairs), replace_sub(t[2], pairs))
    if tag in ('con', 'con*'):
        return (tag, t[1], [replace_sub(a, pairs) for a in t[2]]) + t[3:]
    if tag == 'elim':
        return ('elim', replace_sub(t[1], pairs),
                replace_sub(t[2], pairs),
                {k: replace_sub(c, pairs) for k, c in t[3].items()})
    return t  # mu: leave declarations alone


def abstraction_motives(sc, goal, scrut_nm, idxvals):
    """All goal-abstraction motives, constant motive first, full
    abstraction last. Unsound subsets are filtered by the caller's
    typecheck."""
    gq = quote(goal, sc.l, sc.names)
    slots = [(quote(iv, sc.l, sc.names), f'i{sc.l}.{j}')
             for j, iv in enumerate(idxvals)]
    slots.append((('var', scrut_nm), f'x{sc.l}.s'))
    out, seen = [], set()
    for mask in range(1 << len(slots)):
        pairs = [slots[j] for j in range(len(slots)) if mask >> j & 1]
        pairs.sort(key=lambda p: -count_nodes(p[0]))
        mt = replace_sub(gq, pairs) if pairs else gq
        for j in range(len(slots) - 1, -1, -1):
            mt = ('lam', slots[j][1], mt)
        key = to_str(mt)
        if key not in seen:
            seen.add(key)
            out.append(mt)
    return out


def motive_type_v(d, denv, selfB, glev):
    def mk(i, e, acc):
        if i == len(d['indices']):
            return ('VPi', 'x', vapps(selfB, acc), lambda _v: ('VU', glev))
        nm, T = d['indices'][i]
        return ('VPi', nm, eval_(T, e),
                lambda v, i=i, e=e, nm=nm, acc=acc:
                    mk(i + 1, {**e, nm: v}, acc + [v]))

    return mk(0, dict(denv), [])


def try_motive(sc, mt, mTy, idx, scrutV, goal):
    """Check a motive term; return its value if it fits the goal."""
    try:
        emt = check(sc.ctx, sc.env, sc.l, mt, mTy)
        Pv = eval_(emt, sc.env)
        if safe_conv(vapps(Pv, list(idx) + [scrutV]), goal, sc.l):
            return Pv
    except (TypeErr, OutOfFuel):
        pass
    return None


# ---------------------------------------------------------------------------
# Sharing: free-occurrence counting for the let production's used->=2
# discipline (an unused let is dead code; a single-use let is always
# beaten by inlining, so neither spelling is ever generated).
# ---------------------------------------------------------------------------

def count_uses(t, x):
    """Free occurrences of the variable x in t."""
    tag = t[0]
    if tag == 'var':
        return 1 if t[1] == x else 0
    if tag == 'u':
        return 0
    if tag == 'pi':
        return (count_uses(t[2], x)
                + (0 if t[1] == x else count_uses(t[3], x)))
    if tag == 'lam':
        return 0 if t[1] == x else count_uses(t[2], x)
    if tag == 'app':
        return count_uses(t[1], x) + count_uses(t[2], x)
    if tag == 'let':
        return (count_uses(t[2], x)
                + (0 if t[1] == x else count_uses(t[3], x)))
    if tag == 'the':
        return count_uses(t[1], x) + count_uses(t[2], x)
    if tag in ('con', 'con*'):
        return sum(count_uses(a, x) for a in t[2])
    if tag == 'elim':
        return (count_uses(t[1], x) + count_uses(t[2], x)
                + sum(count_uses(c, x) for c in t[3].values()))
    if tag == 'mu':
        d, n = t[1], 0
        bound = False
        for nm, T in d['indices']:
            if not bound:
                n += count_uses(T, x)
            bound = bound or nm == x
        for _tag, fields, res in d['cons']:
            b = False
            for f in fields:
                if not b:
                    if f[0] == 'arg':
                        n += count_uses(f[2], x)
                    else:
                        n += sum(count_uses(i, x) for i in f[2])
                b = b or f[1] == x
            if not b:
                n += sum(count_uses(r, x) for r in res)
        return n
    return 0


# ---------------------------------------------------------------------------
# Enumeration: all inhabitants of exactly `size` nodes, smallest first at
# the caller. Results are memoized per (goal, size, scope signature);
# every emitted candidate is re-checked at the root.
# ---------------------------------------------------------------------------

ENUM_CACHE = {}


def enum_at(sc, goal, size):
    try:
        key = (to_str(quote(goal, sc.l, sc.names)), size, sc.sig)
    except (TypeErr, OutOfFuel):
        key = None
    if key is not None and key in ENUM_CACHE:
        yield from ENUM_CACHE[key]
        return
    out = []
    for t in _enum_at(sc, goal, size):
        out.append(t)
        yield t
    if key is not None:
        ENUM_CACHE[key] = out


def _enum_at(sc, goal, size):
    if size < 1:
        return
    if size == 1:
        for nm, tv in sc.vars:
            if safe_conv(tv, goal, sc.l):
                yield ('var', nm)
        if goal[0] == 'VU' and goal[1] >= 1:
            yield ('u', goal[1] - 1)
    if goal[0] == 'VPi':
        x = f'x{sc.l}'
        sc2, xv = sc.bind(x, goal[2])
        for b in enum_at(sc2, capply(goal[1], goal[3], xv), size - 1):
            yield ('lam', x, b)
    if is_data(goal):
        yield from enum_cons(sc, goal, size)
    if goal[0] == 'VU' and size >= 3:
        for ds in range(1, size - 1):
            for dA in enum_at(sc, goal, ds):
                try:
                    Av = eval_arg(sc, dA, goal)
                except (TypeErr, OutOfFuel):
                    continue
                x = f'x{sc.l}'
                sc2, _ = sc.bind(x, Av)
                for dB in enum_at(sc2, goal, size - 1 - ds):
                    yield ('pi', x, dA, dB)
    yield from enum_spines(sc, goal, size)
    yield from enum_elims(sc, goal, size)
    yield from enum_lets(sc, goal, size)


def enum_cons(sc, goal, size):
    d, denv, idx = mu_parts(goal)
    selfB = ('VMu', d, denv, ())
    for tag, fields, res in d['cons']:
        if 1 + len(fields) > size and fields:
            continue

        def go(i, fe, args, rem, tag=tag, fields=fields, res=res):
            if i == len(fields):
                if rem:
                    return
                try:
                    if all(safe_conv(eval_(r, fe), g, sc.l)
                           for g, r in zip(idx, res)):
                        yield ('con', tag, args)
                except (TypeErr, OutOfFuel):
                    pass
                return
            f = fields[i]
            try:
                if f[0] == 'arg':
                    Tv = eval_(f[2], fe)
                else:
                    Tv = vapps(selfB, [eval_(x, fe) for x in f[2]])
            except (TypeErr, OutOfFuel):
                return
            hi = rem - (len(fields) - i - 1)
            for s_i in range(1, hi + 1):
                for a in enum_at(sc, Tv, s_i):
                    try:
                        av = eval_arg(sc, a, Tv)
                    except (TypeErr, OutOfFuel):
                        continue
                    yield from go(i + 1, {**fe, f[1]: av},
                                  args + [a], rem - s_i)

        if fields:
            yield from go(0, dict(denv), [], size - 1)
        elif size == 1:
            yield from go(0, dict(denv), [], 0)


def head_compatible(headty, goal, l):
    """Rigid-head prune: skip a spine head whose saturated result can
    never convert to the goal."""
    if goal[0] == 'VPi':
        return True  # partial applications may stop at any Pi
    tv, k = headty, l + 4096
    try:
        while tv[0] == 'VPi':
            tv = capply(tv[1], tv[3], vvar(k))
            k += 1
    except (TypeErr, OutOfFuel):
        return True
    if tv[0] == 'VMu' and goal[0] == 'VMu':
        return tv[1] is goal[1]
    if tv[0] == 'VMu' and goal[0] == 'VU':
        return False
    if tv[0] == 'VU' and goal[0] == 'VMu':
        return False
    return True


def enum_spines(sc, goal, size):
    for nm, tv in sc.vars:
        if tv[0] == 'VPi' and head_compatible(tv, goal, sc.l):
            yield from spine(sc, ('var', nm), tv, 1, goal, size)


def spine(sc, t, tv, used, goal, size):
    if t[0] == 'app' and used == size and safe_conv(tv, goal, sc.l):
        yield t
    if tv[0] != 'VPi':
        return
    for asize in range(1, size - used):
        for a in enum_at(sc, tv[2], asize):
            try:
                av = eval_arg(sc, a, tv[2])
            except (TypeErr, OutOfFuel):
                continue
            yield from spine(sc, ('app', t, a), capply(tv[1], tv[3], av),
                             used + 1 + asize, goal, size)


def enum_elims(sc, goal, size):
    for nm, tv in sc.vars:
        if not is_data(tv):
            continue
        d, denv, idx = mu_parts(tv)
        ncons = len(d['cons'])
        if size < 3 + ncons:
            continue
        glev = goal_level(sc, goal)
        selfB = ('VMu', d, denv, ())
        mTy = motive_type_v(d, denv, selfB, glev)
        scrutV = sc.env[nm]
        cands = [(1, mt) for mt in abstraction_motives(sc, goal, nm, idx)]
        for msz in range(1, size - 2 - ncons + 1):
            for mt in enum_at(sc, mTy, msz):
                cands.append((msz, mt))
        seen = set()
        for charge, mt in cands:
            key = to_str(mt)
            if key in seen or size - 2 - charge < ncons:
                continue
            seen.add(key)
            Pv = try_motive(sc, mt, mTy, idx, scrutV, goal)
            if Pv is None:
                continue
            try:
                ctypes = [(tag, case_type(denv, selfB, Pv, tag, fields,
                                          res))
                          for tag, fields, res in d['cons']]
            except (TypeErr, OutOfFuel):
                continue

            def gocases(i, rem, acc, ctypes=ctypes):
                if i == ncons:
                    if rem == 0:
                        yield dict(acc)
                    return
                tag, ct = ctypes[i]
                hi = rem - (ncons - i - 1)
                for s_i in range(1, hi + 1):
                    for c in enum_at(sc, ct, s_i):
                        yield from gocases(i + 1, rem - s_i,
                                           acc + [(tag, c)])

            for cs in gocases(0, size - 2 - charge, []):
                yield ('elim', ('var', nm), mt, cs)


def enum_neutrals(sc, size):
    """Inferable non-variable terms with their type values: application
    spines of in-scope functions, including partial applications (a
    shared partial application is a legitimate binding)."""
    for nm, tv in sc.vars:
        if tv[0] == 'VPi':
            yield from neutral_spine(sc, ('var', nm), tv, 1, size)


def neutral_spine(sc, t, tv, used, size):
    if used == size and t[0] == 'app':
        yield t, tv
    if tv[0] != 'VPi':
        return
    for asize in range(1, size - used):
        for a in enum_at(sc, tv[2], asize):
            try:
                av = eval_arg(sc, a, tv[2])
            except (TypeErr, OutOfFuel):
                continue
            yield from neutral_spine(sc, ('app', t, a),
                                     capply(tv[1], tv[3], av),
                                     used + 1 + asize, size)


def enum_lets(sc, goal, size):
    """('let', x, v, b) in maximal-sharing form only: v is a
    non-variable inferable term, bound transparently (the body scope
    carries v's value, so definitional unfolding works during body
    enumeration), and b must use x at least twice — the spellings a
    let shares with plain enumeration are never emitted. Smallest v is
    a 3-node spine and smallest 2-use body is 3 nodes, hence size 7."""
    if size < 7:
        return
    x = f'k{sc.l}.{len(sc.defs)}'
    for vs in range(3, size - 3):
        for vt, vT in enum_neutrals(sc, vs):
            try:
                vv = eval_arg(sc, vt, vT)
            except (TypeErr, OutOfFuel):
                continue
            sc2 = sc.bind_def(x, vT, vv)
            for b in enum_at(sc2, goal, size - 1 - vs):
                if count_uses(b, x) >= 2:
                    yield ('let', x, vt, b)


def enumerate_goal(sc, goal, want, max_size):
    seen, found = set(), 0
    for size in range(1, max_size + 1):
        for t in enum_at(sc, goal, size):
            key = to_str(t)
            if key in seen:
                continue
            seen.add(key)
            try:
                et = check(sc.ctx, sc.env, sc.l, t, goal)
            except (TypeErr, OutOfFuel):
                continue
            yield t, et, size
            found += 1
            if found >= want:
                return


# ---------------------------------------------------------------------------
# Sampling: weighted random descent with retries; index mismatches and
# fuel blowups are rejections, so the realized distribution is the DL
# prior conditioned on typeability and feasibility.
# ---------------------------------------------------------------------------

def weighted(rng, pairs):
    total = sum(w for _, w in pairs)
    pick = rng.uniform(0, total)
    acc = 0.0
    for item, w in pairs:
        acc += w
        if pick <= acc:
            return item
    return pairs[-1][0]


DESC_N = [0]


def sample_desc(sc, rng):
    """A fresh declaration with its parts drawn through the term
    sampler itself: index and field types are sampled type goals
    (fields in the scope extended by earlier fields, so dependent
    fields arise), and rec targets / result indices are sampled terms
    at the index type over those fields -- sample_at's variable bias
    lands them on the fields, which is where the index-checked
    (theorem-bearing) constructors live. At most one index, so the
    telescope is never dependent. Returns (('mu', d), index type
    values); an indexed desc types at index -> U0, so a U0 caller
    must apply it (sample_kind does)."""
    DESC_N[0] += 1
    indices, ivs = [], []
    if rng.random() < 0.4:
        iT = sample_at(sc, ('VU', 0), 2, rng)
        indices.append(('i0', iT))
        ivs.append(eval_arg(sc, iT, ('VU', 0)))
    cons = []
    ncons = 1 + (rng.random() < 0.75) + (rng.random() < 0.3)
    for ci in range(ncons):
        fsc, fields = sc, []
        nf = rng.choice([0, 0, 1, 1, 2])
        for fi in range(nf):
            if ci > 0 and rng.random() < 0.45:
                fields.append(('rec', f'r{fi}',
                               [sample_at(fsc, iv, 2, rng)
                                for iv in ivs]))
            else:
                T = sample_at(fsc, ('VU', 0), 3, rng)
                Tv = eval_arg(fsc, T, ('VU', 0))
                fields.append(('arg', f'a{fi}', T))
                fsc, _ = fsc.bind(f'a{fi}', Tv)
        cons.append((f'c{ci}', fields,
                     [sample_at(fsc, iv, 3, rng) for iv in ivs]))
    return (('mu', {'name': f'T{DESC_N[0]}', 'indices': indices,
                    'cons': cons}), ivs)


def sample_at(sc, goal, budget, rng, depth=0):
    STEPS[0] -= 1
    if STEPS[0] < 0:
        raise Exhausted()
    if depth > 40:
        raise Fail()
    if goal[0] == 'VPi':
        x = f'x{sc.l}'
        sc2, xv = sc.bind(x, goal[2])
        return ('lam', x,
                sample_at(sc2, capply(goal[1], goal[3], xv),
                          budget - 1, rng, depth + 1))
    opts = []
    match_vars = [nm for nm, tv in sc.vars if safe_conv(tv, goal, sc.l)]
    if match_vars:
        opts.append((('var',), 1.6))
    if is_data(goal):
        opts.append((('con',), 1.5))
    if budget >= 4 and any(is_data(tv) for _, tv in sc.vars):
        opts.append((('elim',), 1.0))
    if goal[0] == 'VU':
        if goal[1] >= 1:
            opts.append((('u',), 0.2))
        if budget >= 3:  # a pi is never cheaper than 3 nodes
            opts.append((('pi',), 0.7))
        if goal[1] == 0 and budget >= 4:
            # sample_desc's declarations live in U0; the budget gate
            # keeps descs out of their own sampled field types
            opts.append((('data',), 0.9))
    if budget >= 3 and any(tv[0] == 'VPi' for _, tv in sc.vars):
        opts.append((('spine',), 1.2))
    if budget >= 7 and any(tv[0] == 'VPi' for _, tv in sc.vars):
        opts.append((('let',), 0.5))
    if not opts:
        raise Fail()

    for _try in range(8):
        kind = weighted(rng, opts)[0]
        try:
            return sample_kind(sc, goal, budget, rng, depth, kind,
                               match_vars)
        except (Fail, TypeErr, OutOfFuel):
            continue
    raise Fail()


def sample_kind(sc, goal, budget, rng, depth, kind, match_vars):
    if kind == 'var':
        if not match_vars:
            raise Fail()
        return ('var', rng.choice(match_vars))
    if kind == 'u':
        return ('u', goal[1] - 1)
    if kind == 'pi':
        dA = sample_at(sc, goal, max(1, budget // 3), rng, depth + 1)
        Av = eval_arg(sc, dA, goal)
        x = f'x{sc.l}'
        sc2, _ = sc.bind(x, Av)
        dB = sample_at(sc2, goal, max(1, budget - 1 - count_nodes(dA)),
                       rng, depth + 1)
        return ('pi', x, dA, dB)
    if kind == 'data':
        t, ivs = sample_desc(sc, rng)
        for iv in ivs:   # indexed families arrive applied
            t = ('app', t, sample_at(sc, iv, 3, rng, depth + 1))
        check(sc.ctx, sc.env, sc.l, t, goal)
        return t
    if kind == 'con':
        d, denv, idx = mu_parts(goal)
        if not d['cons']:
            raise Fail()
        selfB = ('VMu', d, denv, ())
        # small budgets should prefer non-recursive constructors
        ws = [(c, 0.4 if any(f[0] == 'rec' for f in c[1]) and budget < 3
               else 1.0) for c in d['cons']]
        tag, fields, res = weighted(rng, ws)
        fe, args = dict(denv), []
        share = max(1, (budget - 1) // max(1, len(fields)))
        for f in fields:
            if f[0] == 'arg':
                Tv = eval_(f[2], fe)
            else:
                Tv = vapps(selfB, [eval_(x, fe) for x in f[2]])
            a = sample_at(sc, Tv, share, rng, depth + 1)
            fe[f[1]] = eval_arg(sc, a, Tv)
            args.append(a)
        for g, r in zip(idx, res):
            if not safe_conv(eval_(r, fe), g, sc.l):
                raise Fail()
        return ('con', tag, args)
    if kind == 'spine':
        heads = [(nm, tv) for nm, tv in sc.vars
                 if tv[0] == 'VPi' and head_compatible(tv, goal, sc.l)]
        if not heads:
            raise Fail()
        nm, tv = heads[rng.randrange(len(heads))]
        t, used = ('var', nm), 1
        while tv[0] == 'VPi':
            a = sample_at(sc, tv[2], max(1, (budget - used) // 2),
                          rng, depth + 1)
            av = eval_arg(sc, a, tv[2])
            t = ('app', t, a)
            used += 1 + count_nodes(a)
            tv = capply(tv[1], tv[3], av)
        if not safe_conv(tv, goal, sc.l):
            raise Fail()
        return t
    if kind == 'let':
        heads = [(nm, tv) for nm, tv in sc.vars if tv[0] == 'VPi']
        if not heads:
            raise Fail()
        nm, tv = heads[rng.randrange(len(heads))]
        t, used = ('var', nm), 1
        while tv[0] == 'VPi':
            a = sample_at(sc, tv[2], max(1, (budget - used) // 3),
                          rng, depth + 1)
            av = eval_arg(sc, a, tv[2])
            t = ('app', t, a)
            used += 1 + count_nodes(a)
            tv = capply(tv[1], tv[3], av)
        x = f'k{sc.l}.{len(sc.defs)}'
        sc2 = sc.bind_def(x, tv, eval_arg(sc, t, tv))
        b = sample_at(sc2, goal, max(1, budget - 1 - used),
                      rng, depth + 1)
        if count_uses(b, x) < 2:
            raise Fail()  # inlining is never worse: reject the spelling
        return ('let', x, t, b)
    if kind == 'elim':
        scruts = [(nm, tv) for nm, tv in sc.vars if is_data(tv)]
        if not scruts:
            raise Fail()
        nm, tv = scruts[rng.randrange(len(scruts))]
        d, denv, idx = mu_parts(tv)
        glev = goal_level(sc, goal)
        selfB = ('VMu', d, denv, ())
        mTy = motive_type_v(d, denv, selfB, glev)
        mts = abstraction_motives(sc, goal, nm, idx)
        ws = [(mt, 0.5 if i == len(mts) - 1 else
               0.4 if i == 0 else 0.25) for i, mt in enumerate(mts)]
        Pv, mt = None, None
        for _ in range(4):
            cand = weighted(rng, ws)
            Pv = try_motive(sc, cand, mTy, idx, sc.env[nm], goal)
            if Pv is not None:
                mt = cand
                break
        if Pv is None:
            raise Fail()
        cases = {}
        share = max(1, (budget - 2) // max(1, len(d['cons'])))
        for tag, fields, res in d['cons']:
            ct = case_type(denv, selfB, Pv, tag, fields, res)
            cases[tag] = sample_at(sc, ct, share, rng, depth + 1)
        return ('elim', ('var', nm), mt, cases)
    raise Fail()


def sample_goal(sc, goal, rng, min_budget, tau, max_budget, tries=4000):
    for _ in range(tries):
        budget = min(min_budget + int(rng.expovariate(1.0 / tau)),
                     max_budget)
        STEPS[0] = 4000
        try:
            t = sample_at(sc, goal, budget, rng)
            et = check(sc.ctx, sc.env, sc.l, t, goal)
            return t, et
        except (Fail, Exhausted, TypeErr, OutOfFuel, RecursionError):
            continue
    raise RuntimeError('no sample found in tries')


# ---------------------------------------------------------------------------
# Forward mode: construction in the infer direction. A table of
# (term, type) pairs is grown by moves that only ever combine entries
# already known well-typed, and every move reads its result type off
# the construction -- work is proportional to pairs produced, never to
# a goal-directed search that may fail (the sole residue is index
# matching at constructors). Binder forms are Curry-style, so they are
# reachable only through the hypothesis mechanism: a sub-table is
# saturated under x : A and each of its entries discharges to a lam
# (and, for type-valued bodies, a pi). Pairs are priced by joint DL --
# 1 + |type term| + |term|, the everything-pair measure -- and capped.
# ---------------------------------------------------------------------------

FEntry = namedtuple('FEntry', 't et tv v qT dl nkey domkey')

CAPPED = object()   # add() verdict: rejected only by the DL cap


def terminal_level(tv, l):
    """The universe level a Pi chain lands in, or None."""
    k = l + 4096
    try:
        while tv[0] == 'VPi':
            tv = capply(tv[1], tv[3], vvar(k))
            k += 1
    except (TypeErr, OutOfFuel):
        return None
    return tv[1] if tv[0] == 'VU' else None


def type_head(t):
    """The head variable of an application-spine type term, or None."""
    while t[0] == 'app':
        t = t[1]
    return t[1] if t[0] == 'var' else None


class FTable:
    """A forward table over one scope: seeds are the scope's variables
    and U0; moves add pairs. Enumeration closes to a fixpoint under the
    DL cap; sampling takes weighted random steps on the same moves.
    Sub-tables (one per domain a binder move uses) live in the
    hypothesis-extended scope and are keyed by domain entry.

    Candidates are selected by normal-form type key (NbE readback is
    canonical for convertible values, minus function eta on stuck
    components), and the kernel re-check at add() is the authority on
    every admitted pair.

    Cap rejections are cap-tagged rather than cached outright, so the
    cap may be raised (raise_cap) and the closure resumed losslessly;
    stream() yields each entry as it is admitted."""

    def __init__(self, sc, max_dl, depth):
        self.sc, self.max_dl, self.depth = sc, max_dl, depth
        self.entries, self.seen = [], set()
        self.subs, self.tried = {}, set()
        self.emitted = 0    # stream() cursor into entries
        self.stale = False  # cap raised since last close
        self.by_type = {}   # normal-form type string -> [entry index]
        for nm, tv in sc.vars:
            self.add(('var', nm), tv)
        self.add(('u', 0), ('VU', 1))

    def add(self, t, tv, qT=None):
        """Admit a candidate pair: dedup, price, re-check, evaluate.
        qT is the type as a term; when a move has a natural spelling
        (a con's type entry, a discharged pi) it passes it, otherwise
        the type value is quoted."""
        try:
            nq = quote(tv, self.sc.l, self.sc.names)
            if qT is None:
                qT = nq
            key = (to_str(t), to_str(qT))
        except (TypeErr, OutOfFuel):
            return None
        if key in self.seen:
            return None
        if (key, self.max_dl) in self.seen:
            return CAPPED
        dl = 1 + count_nodes(qT) + count_nodes(t)
        if dl > self.max_dl:
            self.seen.add((key, self.max_dl))
            return CAPPED
        self.seen.add(key)
        try:
            et = check(self.sc.ctx, self.sc.env, self.sc.l, t, tv)
            v = eval_(et, self.sc.env)
            domkey = (to_str(quote(tv[2], self.sc.l, self.sc.names))
                      if tv[0] == 'VPi' else None)
        except (TypeErr, OutOfFuel, RecursionError):
            return None
        e = FEntry(t, et, tv, v, qT, dl, to_str(nq), domkey)
        self.by_type.setdefault(e.nkey, []).append(len(self.entries))
        self.entries.append(e)
        return e

    def bucket_of(self, Tv):
        """Indices of entries whose type readback matches Tv's."""
        try:
            key = to_str(quote(Tv, self.sc.l, self.sc.names))
        except (TypeErr, OutOfFuel):
            return []
        return self.by_type.get(key, [])

    def _fresh_move(self, mk):
        return (mk not in self.tried
                and (mk, self.max_dl) not in self.tried)

    def _mark_move(self, mk, r):
        """Permanent outcomes are cached outright; cap rejections are
        cap-tagged so a raised cap retries the move."""
        self.tried.add((mk, self.max_dl) if r is CAPPED else mk)

    # -- moves ------------------------------------------------------------

    def mk_apply(self, fi, ai):
        f, a = self.entries[fi], self.entries[ai]
        if f.tv[0] != 'VPi' or f.t[0] == 'lam':  # redex heads don't infer
            return None
        try:
            tv = capply(f.tv[1], f.tv[3], a.v)
        except (TypeErr, OutOfFuel):
            return None
        return self.add(('app', f.t, a.t), tv)

    def gen_cons(self, ti):
        """Constructor pairs at a table type: fields drawn from the
        table left-to-right dependently, result indices checked."""
        e = self.entries[ti]
        if e.tv[0] != 'VU' or not is_data(e.v):
            return
        d, denv, idx = mu_parts(e.v)
        selfB = ('VMu', d, denv, ())

        def go(tag, fields, res, i, fe, args, picks):
            if i == len(fields):
                leaf = ('c', ti, tag, picks)
                if not self._fresh_move(leaf):
                    return
                ne = None
                try:
                    if all(safe_conv(eval_(r, fe), g, self.sc.l)
                           for g, r in zip(idx, res)):
                        ne = self.add(('con', tag, args), e.v, qT=e.t)
                except (TypeErr, OutOfFuel):
                    pass
                self._mark_move(leaf, ne)
                if ne and ne is not CAPPED:
                    yield ne
                return
            f = fields[i]
            try:
                if f[0] == 'arg':
                    Tv = eval_(f[2], fe)
                else:
                    Tv = vapps(selfB, [eval_(x, fe) for x in f[2]])
            except (TypeErr, OutOfFuel):
                return
            for ci in list(self.bucket_of(Tv)):
                c = self.entries[ci]
                yield from go(tag, fields, res, i + 1,
                              {**fe, f[1]: c.v}, args + [c.t],
                              picks + (ci,))

        for tag, fields, res in d['cons']:
            yield from go(tag, fields, res, 0, dict(denv), [], ())

    def mk_con_random(self, ti, rng):
        e = self.entries[ti]
        if e.tv[0] != 'VU' or not is_data(e.v) or not e.v[1]['cons']:
            return None
        d, denv, idx = mu_parts(e.v)
        selfB = ('VMu', d, denv, ())
        tag, fields, res = d['cons'][rng.randrange(len(d['cons']))]
        fe, args = dict(denv), []
        try:
            for f in fields:
                if f[0] == 'arg':
                    Tv = eval_(f[2], fe)
                else:
                    Tv = vapps(selfB, [eval_(x, fe) for x in f[2]])
                cs = self.bucket_of(Tv)
                if not cs:
                    return None
                c = self.entries[cs[rng.randrange(len(cs))]]
                fe[f[1]] = c.v
                args.append(c.t)
            if not all(safe_conv(eval_(r, fe), g, self.sc.l)
                       for g, r in zip(idx, res)):
                return None
        except (TypeErr, OutOfFuel):
            return None
        return self.add(('con', tag, args), e.v, qT=e.t)

    def _sub(self, di, close):
        """The hypothesis sub-table for domain entry di (or None)."""
        if di in self.subs:
            s = self.subs[di]
            if close and s and s[2].stale:
                s[2].close()   # a raised cap reopened the sub-table
            return s
        dome = self.entries[di]
        sub_max = self.max_dl - 2 - count_nodes(dome.t)
        if self.depth <= 0 or dome.tv[0] != 'VU' or sub_max < 3:
            self.subs[di] = None
            return None
        x = f'x{self.sc.l}'
        sc2, _ = self.sc.bind(x, dome.v)
        sub = FTable(sc2, sub_max, self.depth - 1)
        if close:
            sub.close()
        self.subs[di] = (x, sc2, sub)
        return self.subs[di]

    def mk_lam(self, di, bi):
        s = self.subs.get(di)
        if not s:
            return None
        x, sc2, sub = s
        dome, b = self.entries[di], sub.entries[bi]
        try:
            qB = quote(b.tv, sc2.l, sc2.names)
            piT = ('pi', x, dome.t, qB)
            piV = eval_(piT, self.sc.env)
        except (TypeErr, OutOfFuel):
            return None
        return self.add(('lam', x, b.t), piV, qT=piT)

    def mk_pi(self, di, bi):
        s = self.subs.get(di)
        if not s:
            return None
        x, _, sub = s
        dome, b = self.entries[di], sub.entries[bi]
        if b.tv[0] != 'VU':
            return None
        lev = max(dome.tv[1], b.tv[1])
        return self.add(('pi', x, dome.t, b.t), ('VU', lev), qT=('u', lev))

    def _elim_parts(self, si, mi):
        """Validated (level, case types, result type) for eliminating
        entry si under motive entry mi; failures are negative-cached."""
        hkey = ('eh', si, mi)
        if hkey in self.tried:
            return None
        s, m = self.entries[si], self.entries[mi]
        if (not is_data(s.tv) or s.t[0] in ('con', 'lam')
                or m.tv[0] != 'VPi'):
            self.tried.add(hkey)
            return None
        glev = terminal_level(m.tv, self.sc.l)
        if glev is None:
            self.tried.add(hkey)
            return None
        d, denv, idx = mu_parts(s.tv)
        selfB = ('VMu', d, denv, ())
        if not safe_conv(m.tv, motive_type_v(d, denv, selfB, glev),
                         self.sc.l):
            self.tried.add(hkey)
            return None
        try:
            ctypes = [(tag, case_type(denv, selfB, m.v, tag, fields, res))
                      for tag, fields, res in d['cons']]
            rTv = vapps(m.v, idx + [s.v])
        except (TypeErr, OutOfFuel):
            self.tried.add(hkey)
            return None
        return glev, ctypes, rTv

    def gen_elims(self, si, mi):
        parts = self._elim_parts(si, mi)
        if parts is None:
            return
        glev, ctypes, rTv = parts
        s, m = self.entries[si], self.entries[mi]

        def go(i, acc, picks):
            if i == len(ctypes):
                leaf = ('el', si, mi, picks)
                if not self._fresh_move(leaf):
                    return
                ne = self.add(('elim', s.t, m.t, dict(acc)), rTv)
                self._mark_move(leaf, ne)
                if ne and ne is not CAPPED:
                    yield ne
                return
            tag, ct = ctypes[i]
            for ci in list(self.bucket_of(ct)):
                yield from go(i + 1, acc + [(tag, self.entries[ci].t)],
                              picks + (ci,))

        yield from go(0, [], ())

    def mk_elim_random(self, si, mi, rng):
        parts = self._elim_parts(si, mi)
        if parts is None:
            return None
        glev, ctypes, rTv = parts
        s, m = self.entries[si], self.entries[mi]
        cases = {}
        for tag, ct in ctypes:
            cs = self.bucket_of(ct)
            if not cs:
                return None
            cases[tag] = self.entries[cs[rng.randrange(len(cs))]].t
        return self.add(('elim', s.t, m.t, cases), rTv)

    # -- drivers ----------------------------------------------------------

    def close(self):
        """Saturate to a fixpoint under the DL cap."""
        for _ in self.stream():
            pass
        self.stale = False

    def _drain(self):
        while self.emitted < len(self.entries):
            yield self.entries[self.emitted]
            self.emitted += 1

    def stream(self):
        """Drive the closure, yielding each entry as it is admitted:
        seeds first, then fixpoint-discovery order (not DL order). The
        cursor is table state, so a consumer may stop early and keep
        the table, and after raise_cap() a new stream() resumes with
        only the unseen entries."""
        yield from self._drain()
        for _ in range(64):
            n = len(self.entries)
            for fi in range(n):
                dk = self.entries[fi].domkey
                if dk is None:
                    continue
                for ai in list(self.by_type.get(dk, [])):
                    mk = ('app', fi, ai)
                    if self._fresh_move(mk):
                        self._mark_move(mk, self.mk_apply(fi, ai))
                yield from self._drain()
            for ti in range(n):
                for _ in self.gen_cons(ti):
                    pass
                yield from self._drain()
            for di in range(n):
                if self._sub(di, close=True):
                    _, _, sub = self.subs[di]
                    for bi in range(len(sub.entries)):
                        mk = ('bind', di, bi)
                        if self._fresh_move(mk):
                            r1 = self.mk_lam(di, bi)
                            r2 = self.mk_pi(di, bi)
                            self._mark_move(
                                mk, CAPPED if CAPPED in (r1, r2) else r1)
                yield from self._drain()
            for si in range(n):
                if not is_data(self.entries[si].tv):
                    continue
                for mi in range(n):
                    for _ in self.gen_elims(si, mi):
                        pass
                yield from self._drain()
            if len(self.entries) == n:
                return

    def raise_cap(self, max_dl):
        """Raise the joint-DL cap: re-seed, clear cap-blocked sub-table
        slots, and lift live sub-tables' caps. Cap rejections were
        cap-tagged, never cached outright, so re-closing after a raise
        reaches exactly what a fresh table at the new cap reaches."""
        self.max_dl = max_dl
        self.stale = True
        for nm, tv in self.sc.vars:
            self.add(('var', nm), tv)
        self.add(('u', 0), ('VU', 1))
        for di in [di for di, s in self.subs.items() if s is None]:
            del self.subs[di]
        for di, (_x, _sc2, sub) in self.subs.items():
            sub.raise_cap(max_dl - 2 - count_nodes(self.entries[di].t))

    def random_step(self, rng):
        """One weighted random move; the new pair, or None (a
        cap-rejected move is a plain miss)."""
        r = self._random_step(rng)
        return None if r is CAPPED else r

    def _random_step(self, rng):
        n = len(self.entries)
        kind = weighted(rng, [('app', 2.0), ('con', 2.0),
                              ('bind', 1.2), ('elim', 0.6)])
        if kind == 'app':
            fs = [i for i in range(n)
                  if self.entries[i].domkey is not None]
            if not fs:
                return None
            fi = rng.choice(fs)
            cs = self.by_type.get(self.entries[fi].domkey, [])
            return self.mk_apply(fi, rng.choice(cs)) if cs else None
        if kind == 'con':
            ts = [i for i in range(n) if self.entries[i].tv[0] == 'VU'
                  and is_data(self.entries[i].v)]
            if not ts:
                return None
            # indexed families are the theorem-bearing minority (their
            # constructors are the index-checked ones): visit them often
            ix = [i for i in ts if self.entries[i].v[1]['indices']]
            pool = ix if ix and rng.random() < 0.5 else ts
            return self.mk_con_random(rng.choice(pool), rng)
        if kind == 'bind':
            ds = [i for i in range(n) if self.entries[i].tv[0] == 'VU']
            if not ds:
                return None
            di = rng.choice(ds)
            s = self._sub(di, close=False)
            if s is None:
                return None
            _, _, sub = s
            for _ in range(3):
                sub.random_step(rng)
            if not sub.entries:
                return None
            bi = rng.randrange(len(sub.entries))
            if sub.entries[bi].tv[0] == 'VU' and rng.random() < 0.35:
                return self.mk_pi(di, bi)
            return self.mk_lam(di, bi)
        ss = [i for i in range(n) if is_data(self.entries[i].tv)]
        ms = [i for i in range(n) if self.entries[i].tv[0] == 'VPi']
        if not ss or not ms:
            return None
        return self.mk_elim_random(rng.choice(ss), rng.choice(ms), rng)


def forward_enumerate(sc, max_dl, depth=3):
    """All forward pairs within the joint-DL cap, DL order."""
    tab = FTable(sc, max_dl, depth)
    tab.close()
    return sorted(tab.entries,
                  key=lambda e: (e.dl, to_str(e.qT), to_str(e.t)))


def forward_stream(sc, max_dl, depth=3):
    """Forward pairs as a stream: each pair is yielded the moment the
    kernel admits it (fixpoint-discovery order, not DL order), so a
    batch builder can consume lazily instead of waiting for saturation
    plus a sort (forward_enumerate). For DL-banded output drive an
    FTable directly -- close(), sort the entries, raise_cap(), then
    stream() again for the new band. Bands are lossless but only
    approximate DL order: a raised cap can back-fill a *smaller* pair
    whose every derivation passes through a previously-capped
    intermediate."""
    yield from FTable(sc, max_dl, depth).stream()


def forward_sample(sc, rng, max_dl, depth=3, stall=2000):
    """Random forward walk: yields each landed pair; ends after `stall`
    consecutive misses (the table saturating under the cap)."""
    tab = FTable(sc, max_dl, depth)
    misses = 0
    while misses < stall:
        e = tab.random_step(rng)
        if e is None:
            misses += 1
            continue
        misses = 0
        yield e


# ---------------------------------------------------------------------------
# Goal expressions: a tiny s-expression surface over prelude names.
#   (-> A B C)   (pi (x A) B)   (lam (x ...) e)   (let (x v) e)
#   (the T e)   (f a b)   ints for Nat
#   (con c e ...)  a constructor of any type in scope
#   (data Name [((i T) ...)] (c field ... [-> idx ...]) ...)
#     field ::= (x T) | (x rec idx ...); the optional first group is the
#     index telescope. Declarations are terms, so they can appear
#     anywhere in a goal — but note datatypes are generative: write a
#     declaration once and reuse it via let-binding if it must appear
#     twice.
# ---------------------------------------------------------------------------

CON_SUGAR = {'true', 'false', 'tt', 'zero', 'refl', 'nil'}


def parse_goal(src):
    toks = src.replace('(', ' ( ').replace(')', ' ) ').split()
    pos = [0]

    def rd():
        if pos[0] >= len(toks):
            raise ValueError(f'bad goal {src!r}')
        t = toks[pos[0]]
        pos[0] += 1
        if t == '(':
            xs = []
            while pos[0] < len(toks) and toks[pos[0]] != ')':
                xs.append(rd())
            pos[0] += 1
            return xs
        if t == ')':
            raise ValueError(f'bad goal {src!r}')
        return t

    x = rd()
    if pos[0] != len(toks):
        raise ValueError(f'bad goal {src!r}: trailing input')
    return build(x)


def build(x):
    if isinstance(x, str):
        if x == 'U0':
            return ('u', 0)
        if x == 'U1':
            return ('u', 1)
        if x.lstrip('-').isdigit():
            return nat(int(x))
        if x in CON_SUGAR:
            return ('con', x, [])
        return ('var', x)
    if not x:
        raise ValueError('empty form')
    h = x[0]
    if h == '->':
        ts = [build(t) for t in x[1:]]
        b = ts[-1]
        for T in reversed(ts[:-1]):
            b = ('pi', '_', T, b)
        return b
    if h == 'pi':
        return ('pi', x[1][0], build(x[1][1]), build(x[2]))
    if h == 'lam':
        b = build(x[2])
        for p in reversed(x[1]):
            b = ('lam', p, b)
        return b
    if h == 'let':
        return ('let', x[1][0], build(x[1][1]), build(x[2]))
    if h == 'the':
        return ('the', build(x[1]), build(x[2]))
    if h == 'elim':
        # (elim s P (tag => c) ...): the printer's own spelling; the
        # motive's target universe is derived by the kernel
        cases = {}
        for c in x[3:]:
            if len(c) != 3 or c[1] != '=>':
                raise ValueError('bad elim case (want (tag => body))')
            cases[c[0]] = build(c[2])
        return ('elim', build(x[1]), build(x[2]), cases)
    if isinstance(h, str) and h == 'suc':
        return ('con', 'suc', [build(x[1])])
    if h == 'con':
        return ('con', x[1], [build(a) for a in x[2:]])
    if h == 'data':
        name, rest = x[1], x[2:]
        indices = []
        if rest and isinstance(rest[0], list) and rest[0] \
                and isinstance(rest[0][0], list):
            indices = [(i[0], build(i[1])) for i in rest[0]]
            rest = rest[1:]
        cons = []
        for c in rest:
            tag, fields, res, arrow = c[0], [], [], False
            for f in c[1:]:
                if f == '->':
                    arrow = True
                elif arrow:
                    res.append(build(f))
                elif isinstance(f, list) and len(f) >= 2 and f[1] == 'rec':
                    fields.append(('rec', f[0], [build(i) for i in f[2:]]))
                else:
                    fields.append(('arg', f[0], build(f[1])))
            cons.append((tag, fields, res))
        return ('mu', {'name': name, 'indices': indices, 'cons': cons})
    t = build(h)
    for a in x[1:]:
        t = ('app', t, build(a))
    return t


# ---------------------------------------------------------------------------
# Observation: for goals (Nat -> ... -> data), tabulate small inputs.
# ---------------------------------------------------------------------------

def natv(n):
    v = ('VCon', 'zero', [], [])
    for _ in range(n):
        v = ('VCon', 'suc', [v], ['rec'])
    return v


def observe(sc, et, goal, window):
    natV = prelude.ENV['Nat']
    doms = []
    g = goal
    while g[0] == 'VPi' and len(doms) < 2:
        if not safe_conv(g[2], natV, sc.l):
            return None
        doms.append(g[2])
        g = capply(g[1], g[3], natv(0))
    if not doms or g[0] == 'VPi':
        return None
    def render(cells):
        if all(c in ('true', 'false') for c in cells):
            return ''.join('#' if c == 'true' else '.' for c in cells)
        return ' '.join(cells)

    try:
        fv = eval_(et, sc.env)
        if len(doms) == 1:
            return render([to_str(quote(vapp(fv, natv(i)), sc.l, sc.names))
                           for i in range(window)])
        rows = []
        for i in range(window):
            rows.append(render(
                [to_str(quote(vapps(fv, [natv(i), natv(j)]),
                              sc.l, sc.names))
                 for j in range(window)]))
        return '\n           '.join(rows)
    except (TypeErr, OutOfFuel, RecursionError):
        return None


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--goal',
                    help="e.g. '(-> Nat Nat)', '(Id Nat (add 2 2) 4)', "
                         "'(Sig Nat (lam (n) (Id Nat n 2)))', 'U0'; "
                         'optional in forward modes, where it filters '
                         'the stream')
    ap.add_argument('--enumerate', type=int, default=0, metavar='N',
                    help='first N inhabitants in description-length order')
    ap.add_argument('--samples', type=int, default=0, metavar='N',
                    help='N random inhabitants under the DL prior')
    ap.add_argument('--forward', type=int, default=0, metavar='N',
                    help='first N (type, term) pairs grown in the infer '
                         'direction, ordered by joint DL (1+|type|+|term|)')
    ap.add_argument('--forward-samples', type=int, default=0, metavar='N',
                    help='random forward walk: N pairs, each a landed move')
    ap.add_argument('--forward-max', type=int, default=12,
                    help='joint-DL cap for forward construction')
    ap.add_argument('--forward-depth', type=int, default=3,
                    help='binder nesting depth for forward construction')
    ap.add_argument('--theorems', action='store_true',
                    help='forward modes: keep only Id-typed pairs '
                         '(each theorem arrives with its proof)')
    ap.add_argument('--inhabit', type=int, default=0, metavar='K',
                    help='with a universe goal: also sample K inhabitants '
                         'of each sampled type')
    ap.add_argument('--use', default='add,mul,Nat,Bool',
                    help='comma-separated prelude names exposed as '
                         'variables to the generator')
    ap.add_argument('--postulate', action='append', default=[],
                    metavar='NAME=TYPE',
                    help="add an axiom, e.g. --postulate 'F=U0' "
                         "--postulate 'fadd=(-> F F F)'; postulates are "
                         'auto-exposed and compute nothing (free-algebra '
                         'syntax; postulated equalities break canonicity '
                         'for goals that use them)')
    ap.add_argument('--respell', type=float, default=0.0, metavar='P',
                    help='sampled modes (--samples, --forward-samples): '
                         'probability a pair is re-spelled through the '
                         'erased syntax (the, single-use let, redex '
                         'under an ascribed lambda) and re-checked')
    ap.add_argument('--max-size', type=int, default=11)
    ap.add_argument('--min-budget', type=int, default=3)
    ap.add_argument('--max-budget', type=int, default=60)
    ap.add_argument('--tau', type=float, default=10.0)
    ap.add_argument('--window', type=int, default=8)
    ap.add_argument('--dedup', action='store_true',
                    help='deduplicate by observed grid (observable goals): '
                         'enumerate data points, not programs')
    ap.add_argument('--seed', type=int, default=None)
    args = ap.parse_args()

    use = [u for u in args.use.split(',') if u]
    for spec in args.postulate:
        nm, _, ty = spec.partition('=')
        if not ty:
            sys.exit(f"--postulate: expected NAME=TYPE, got {spec!r}")
        prelude.postulate(nm.strip(), parse_goal(ty))
        use.append(nm.strip())
    for u in use:
        if u not in prelude.CTX:
            sys.exit(f'--use: unknown name {u!r}')
    sc = root_scope(use)
    goalV = None
    if args.goal:
        goalT = parse_goal(args.goal)
        _, egoal = infer_type(sc.ctx, sc.env, 0, goalT)
        register_local_data(egoal, sc)
        goalV = eval_(egoal, sc.env)
        print(f'goal: {to_str(egoal)}   '
              f'(exposed: {", ".join(use) if use else "nothing"})')
    elif not (args.forward or args.forward_samples):
        sys.exit('--goal is required unless --forward/--forward-samples')

    rng = random.Random(args.seed)
    shown = 0

    if args.forward or args.forward_samples:
        def keep(e):
            if goalV is not None and not safe_conv(e.tv, goalV, 0):
                return False
            return not args.theorems or type_head(e.qT) == 'Id'

        if args.forward:
            stream = iter(forward_enumerate(sc, args.forward_max,
                                            args.forward_depth))
            want = args.forward
        else:
            stream = forward_sample(sc, rng, args.forward_max,
                                    args.forward_depth)
            want = args.forward_samples
        for e in stream:
            if not keep(e):
                continue
            if (args.respell and args.forward_samples
                    and rng.random() < args.respell):
                r = respell(sc, e.t, e.tv, rng)
                if r:
                    nt, net = r
                    e = e._replace(t=nt, et=net,
                                   dl=1 + count_nodes(e.qT)
                                   + count_nodes(nt))
            print(f'#{shown:03d} [DL {e.dl}]  {to_str(e.t)}  :  '
                  f'{to_str(e.qT)}')
            obs = observe(sc, e.et, e.tv, args.window)
            if obs:
                print(f'           {obs}')
            shown += 1
            if shown >= want:
                break
        if shown < want:
            print(f'({shown} pairs within DL {args.forward_max})')
        return

    if args.enumerate:
        seen_obs = set()
        for t, et, size in enumerate_goal(sc, goalV, 10 ** 9,
                                          args.max_size):
            obs = observe(sc, et, goalV, args.window)
            if args.dedup and obs is not None:
                if obs in seen_obs:
                    continue
                seen_obs.add(obs)
            print(f'#{shown:03d} [DL {size}]  {to_str(t)}')
            if obs:
                print(f'           {obs}')
            shown += 1
            if shown >= args.enumerate:
                break
        if not shown:
            print(f'no inhabitants of size <= {args.max_size} found')
        return

    n = args.samples or 10
    seen = set()
    for _ in range(n):
        t, et = sample_goal(sc, goalV, rng, args.min_budget, args.tau,
                            args.max_budget)
        if args.respell and rng.random() < args.respell:
            r = respell(sc, t, goalV, rng)
            if r:
                t, et = r
        key = to_str(t)
        dup = ' (dup)' if key in seen else ''
        seen.add(key)
        print(f'#{shown:03d} [{count_nodes(t)} nodes]{dup}  {to_str(t)}')
        obs = observe(sc, et, goalV, args.window)
        if obs:
            print(f'           {obs}')
        if args.inhabit and goalV[0] == 'VU':
            register_local_data(et, sc)
            tyV = eval_(et, sc.env)
            for k in range(args.inhabit):
                try:
                    it, _ = sample_goal(sc, tyV, rng, 1, 4.0, 20,
                                        tries=400)
                    print(f'      inhabitant: {to_str(it)}')
                except RuntimeError:
                    print('      inhabitant: (none found)')
                    break
        shown += 1


if __name__ == '__main__':
    main()
