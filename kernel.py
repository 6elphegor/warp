#!/usr/bin/env python3
"""Warp kernel: a minimal dependently typed core for sampling and
enumerating inhabitants of types (see LANGUAGE.md).

The term language has exactly one binder family and one data mechanism:

    ('u', l)                          universe U l (predicative, l : 0, 1, ...)
    ('var', x)
    ('pi', x, A, B)                   dependent function type
    ('lam', x, b)                     unannotated; checked against a Pi
    ('app', f, a)
    ('let', x, v, b)                  transparent local definition: v is
                                      inferred, x is bound to v's *value*
                                      (definitional unfolding for free)
    ('the', T, t)                     type ascription: t checked at T,
                                      inferable; erased at evaluation
    ('mu', desc)                      a datatype, first-class term
    ('con', tag, [args])              constructor application (surface;
                                      elaborates to ('con*', tag, args, kinds))
    ('elim', scrut, motive, {tag: case})
                                      the generic dependent eliminator;
                                      the motive's target universe is
                                      derived from the motive, never
                                      stored (see infer_elim)

A desc is the entire "data declaration", made of ordinary terms:

    {'name': str,
     'indices': [(x, T), ...],        index telescope (dependent)
     'cons': [(tag, fields, res), ...]}
    fields: ('arg', x, T)             ordinary field, T a type term
          | ('rec', x, [i, ...])      recursive field at the given indices
    res:    [i, ...]                  result indices of the constructor

Strict positivity is by construction (self-reference exists only as
'rec'); termination is by construction (recursion exists only through
'elim', whose reducts are structurally smaller). There is no positivity
checker and no guard condition. Constructors targeting particular
indices are checked definitionally at 'con' (so Id with J is a library
definition, not a kernel type). Evaluation is NbE; conversion is
untyped value comparison with eta for functions. Datatypes are
generative: two textually identical descs are distinct types.
"""

import sys

sys.setrecursionlimit(200000)


class TypeErr(Exception):
    pass


class OutOfFuel(Exception):
    pass


FUEL = [10 ** 8]


def set_fuel(n):
    FUEL[0] = n


def tick():
    FUEL[0] -= 1
    if FUEL[0] < 0:
        raise OutOfFuel()


# ---------------------------------------------------------------------------
# Values.
#   ('VU', l) ('VPi', x, dom, clo) ('VLam', x, clo)
#   ('VMu', desc, env, idx_tuple)          possibly partially applied
#   ('VCon', tag, [args], kinds)
#   ('VNe', head, spine)                   head = ('lvl', k);
#       spine entries: ('app', v) | ('elim', motiveV, {tag: (env, term)})
# A closure `clo` is either (env, term) or a Python function.
# ---------------------------------------------------------------------------

def capply(x, clo, v):
    if callable(clo):
        return clo(v)
    env, body = clo
    return eval_(body, {**env, x: v})


def vvar(l):
    return ('VNe', ('lvl', l), ())


def eval_(t, env):
    tick()
    tag = t[0]
    if tag == 'u':
        return ('VU', t[1])
    if tag == 'var':
        try:
            return env[t[1]]
        except KeyError:
            raise TypeErr(f'unbound variable {t[1]}')
    if tag == 'pi':
        return ('VPi', t[1], eval_(t[2], env), (env, t[3]))
    if tag == 'lam':
        return ('VLam', t[1], (env, t[2]))
    if tag == 'app':
        return vapp(eval_(t[1], env), eval_(t[2], env))
    if tag == 'let':
        return eval_(t[3], {**env, t[1]: eval_(t[2], env)})
    if tag == 'the':
        return eval_(t[2], env)
    if tag == 'mu':
        return ('VMu', t[1], env, ())
    if tag == 'con*':
        return ('VCon', t[1], [eval_(a, env) for a in t[2]], t[3])
    if tag == 'elim':
        _, s, m, cases = t
        return velim(eval_(s, env), eval_(m, env),
                     {k: (env, c) for k, c in cases.items()})
    if tag == 'con':
        raise TypeErr('unelaborated con reached eval')
    raise TypeErr(f'bad term {t!r}')


def vapp(f, a):
    tick()
    k = f[0]
    if k == 'VLam':
        return capply(f[1], f[2], a)
    if k == 'VMu':
        return ('VMu', f[1], f[2], f[3] + (a,))
    if k == 'VNe':
        return ('VNe', f[1], f[2] + (('app', a),))
    raise TypeErr('applying a non-function value')


def vapps(f, args):
    for a in args:
        f = vapp(f, a)
    return f


def velim(s, P, cases):
    tick()
    if s[0] == 'VCon':
        _, tag, args, kinds = s
        env, ct = cases[tag]
        f = eval_(ct, env)
        for a, k in zip(args, kinds):
            f = vapp(f, a)
            if k == 'rec':
                f = vapp(f, velim(a, P, cases))
        return f
    if s[0] == 'VNe':
        return ('VNe', s[1], s[2] + (('elim', P, cases),))
    raise TypeErr('elim of a non-data value')


# ---------------------------------------------------------------------------
# Free variables (for desc identity under conv, and printing).
# ---------------------------------------------------------------------------

def term_fvs(t):
    tag = t[0]
    if tag == 'var':
        return {t[1]}
    if tag == 'u':
        return set()
    if tag == 'pi':
        return term_fvs(t[2]) | (term_fvs(t[3]) - {t[1]})
    if tag == 'lam':
        return term_fvs(t[2]) - {t[1]}
    if tag == 'app':
        return term_fvs(t[1]) | term_fvs(t[2])
    if tag == 'let':
        return term_fvs(t[2]) | (term_fvs(t[3]) - {t[1]})
    if tag == 'the':
        return term_fvs(t[1]) | term_fvs(t[2])
    if tag in ('con', 'con*'):
        return set().union(set(), *[term_fvs(a) for a in t[2]])
    if tag == 'elim':
        _, s, m, cases = t
        return (term_fvs(s) | term_fvs(m)
                | set().union(set(), *[term_fvs(c) for c in cases.values()]))
    if tag == 'mu':
        return desc_fvs_raw(t[1])
    raise TypeErr(f'bad term {t!r}')


def desc_fvs_raw(d):
    fv, bound = set(), set()
    for nm, T in d['indices']:
        fv |= term_fvs(T) - bound
        bound.add(nm)
    for _tag, fields, res in d['cons']:
        b = set()
        for f in fields:
            if f[0] == 'arg':
                fv |= term_fvs(f[2]) - b
            else:
                fv |= set().union(set(), *[term_fvs(i) for i in f[2]]) - b
            b.add(f[1])
        for r in res:
            fv |= term_fvs(r) - b
    return fv


def desc_fvs(d):
    if '_fv' not in d:
        d['_fv'] = frozenset(desc_fvs_raw(d))
    return d['_fv']


# ---------------------------------------------------------------------------
# Conversion: untyped value comparison, eta for functions. Two VMu values
# are convertible iff they arose from the same desc (generativity), close
# over convertible values, and are applied to convertible indices.
# ---------------------------------------------------------------------------

def conv(a, b, l):
    tick()
    ka, kb = a[0], b[0]
    if ka == 'VU' and kb == 'VU':
        return a[1] == b[1]
    if ka == 'VPi' and kb == 'VPi':
        if not conv(a[2], b[2], l):
            return False
        x = vvar(l)
        return conv(capply(a[1], a[3], x), capply(b[1], b[3], x), l + 1)
    if ka == 'VLam' or kb == 'VLam':
        x = vvar(l)
        return conv(vapp(a, x), vapp(b, x), l + 1)
    if ka == 'VMu' and kb == 'VMu':
        if a[1] is not b[1] or len(a[3]) != len(b[3]):
            return False
        for nm in desc_fvs(a[1]):
            if not conv(a[2][nm], b[2][nm], l):
                return False
        return all(conv(x, y, l) for x, y in zip(a[3], b[3]))
    if ka == 'VCon' and kb == 'VCon':
        return (a[1] == b[1] and len(a[2]) == len(b[2])
                and all(conv(x, y, l) for x, y in zip(a[2], b[2])))
    if ka == 'VNe' and kb == 'VNe':
        if a[1] != b[1] or len(a[2]) != len(b[2]):
            return False
        for ea, eb in zip(a[2], b[2]):
            if ea[0] != eb[0]:
                return False
            if ea[0] == 'app':
                if not conv(ea[1], eb[1], l):
                    return False
            else:
                _, Pa, ca = ea
                _, Pb, cb = eb
                if not conv(Pa, Pb, l) or set(ca) != set(cb):
                    return False
                for t in ca:
                    va = eval_(ca[t][1], ca[t][0])
                    vb = eval_(cb[t][1], cb[t][0])
                    if not conv(va, vb, l):
                        return False
        return True
    return False


# ---------------------------------------------------------------------------
# Readback (quote). `names[k]` supplies the display name for level k when
# quoting inside a known scope; fresh binders get %-names. Datatypes are
# generative, so quoting a named datatype must produce its *name* (whose
# desc is the original object), never a structural copy: the registry maps
# desc identity to (definition name, parameter names).
# ---------------------------------------------------------------------------

DATA_REGISTRY = {}


def register_data(desc, name, params):
    DATA_REGISTRY[id(desc)] = (name, list(params))

def quote(v, l, names=None):
    tick()
    k = v[0]
    if k == 'VU':
        return ('u', v[1])
    if k == 'VPi':
        x = f'%{l}'
        return ('pi', x, quote(v[2], l, names),
                quote(capply(v[1], v[3], vvar(l)), l + 1, names))
    if k == 'VLam':
        x = f'%{l}'
        return ('lam', x, quote(vapp(v, vvar(l)), l + 1, names))
    if k == 'VCon':
        return ('con', v[1], [quote(a, l, names) for a in v[2]])
    if k == 'VMu':
        reg = DATA_REGISTRY.get(id(v[1]))
        if reg:
            t = ('var', reg[0])
            for p in reg[1]:
                t = ('app', t, quote(v[2][p], l, names))
        else:
            t = ('mu', quote_desc(v[1], v[2], l, names))
        for i in v[3]:
            t = ('app', t, quote(i, l, names))
        return t
    if k == 'VNe':
        h = v[1]
        if h[0] != 'lvl':
            t = ('var', h[1])
        elif names is not None and h[1] < len(names):
            t = ('var', names[h[1]])
        else:
            t = ('var', f'%{h[1]}')
        for e in v[2]:
            if e[0] == 'app':
                t = ('app', t, quote(e[1], l, names))
            else:
                _, P, cs = e
                t = ('elim', t, quote(P, l, names),
                     {tg: quote(eval_(cs[tg][1], cs[tg][0]), l, names)
                      for tg in cs})
        return t
    raise TypeErr(f'bad value {v!r}')


def quote_desc(d, env, l, names=None):
    out = {'name': d.get('name', '_'), 'indices': [], 'cons': []}
    e, ll = dict(env), l
    for nm, T in d['indices']:
        out['indices'].append((nm, quote(eval_(T, e), ll, names)))
        e[nm] = vvar(ll)
        ll += 1
    for tag, fields, res in d['cons']:
        fe, fl, nf = dict(e), ll, []
        for f in fields:
            if f[0] == 'arg':
                nf.append(('arg', f[1], quote(eval_(f[2], fe), fl, names)))
            else:
                nf.append(('rec', f[1],
                           [quote(eval_(i, fe), fl, names) for i in f[2]]))
            fe[f[1]] = vvar(fl)
            fl += 1
        nres = [quote(eval_(r, fe), fl, names) for r in res]
        out['cons'].append((tag, nf, nres))
    return out


# ---------------------------------------------------------------------------
# Bidirectional checking. infer/check return (elaborated) terms; the only
# elaboration is 'con' -> 'con*' (field kinds recorded for the evaluator).
# ctx maps names to type values; env maps names to values (neutrals for
# locals); l is the next fresh de Bruijn level.
# ---------------------------------------------------------------------------

def infer(ctx, env, l, t):
    tag = t[0]
    if tag == 'var':
        if t[1] not in ctx:
            raise TypeErr(f'unbound variable {t[1]}')
        return ctx[t[1]], t
    if tag == 'u':
        return ('VU', t[1] + 1), t
    if tag == 'pi':
        la, eA = infer_type(ctx, env, l, t[2])
        Av = eval_(eA, env)
        x = t[1]
        lb, eB = infer_type({**ctx, x: Av}, {**env, x: vvar(l)}, l + 1, t[3])
        return ('VU', max(la, lb)), ('pi', x, eA, eB)
    if tag == 'app':
        fT, ef = infer(ctx, env, l, t[1])
        if fT[0] != 'VPi':
            raise TypeErr('applying a non-function')
        ea = check(ctx, env, l, t[2], fT[2])
        return capply(fT[1], fT[3], eval_(ea, env)), ('app', ef, ea)
    if tag == 'let':
        vT, ev = infer(ctx, env, l, t[2])
        x = t[1]
        bT, eb = infer({**ctx, x: vT}, {**env, x: eval_(ev, env)}, l, t[3])
        return bT, ('let', x, ev, eb)
    if tag == 'the':
        _, eT = infer_type(ctx, env, l, t[1])
        Tv = eval_(eT, env)
        et = check(ctx, env, l, t[2], Tv)
        return Tv, ('the', eT, et)
    if tag == 'mu':
        lev, ed = check_desc(ctx, env, l, t[1])

        def mk(i, e):
            if i == len(ed['indices']):
                return ('VU', lev)
            nm, T = ed['indices'][i]
            return ('VPi', nm, eval_(T, e),
                    lambda v, i=i, e=e, nm=nm: mk(i + 1, {**e, nm: v}))

        return mk(0, dict(env)), ('mu', ed)
    if tag == 'elim':
        return infer_elim(ctx, env, l, t)
    if tag in ('lam', 'con', 'con*'):
        raise TypeErr(f'{tag} needs a goal type (checking position)')
    raise TypeErr(f'cannot infer {t!r}')


def infer_type(ctx, env, l, t):
    """Infer t and require it to be a type; return (universe level, term)."""
    T, et = infer(ctx, env, l, t)
    if T[0] != 'VU':
        raise TypeErr('expected a type')
    return T[1], et


def check(ctx, env, l, t, goal):
    tag = t[0]
    if tag == 'lam':
        if goal[0] != 'VPi':
            raise TypeErr('lambda checked against a non-Pi type')
        x = t[1]
        xv = vvar(l)
        eb = check({**ctx, x: goal[2]}, {**env, x: xv}, l + 1, t[2],
                   capply(goal[1], goal[3], xv))
        return ('lam', x, eb)
    if tag in ('con', 'con*'):
        # con* is accepted so elaborated terms re-check (elaboration is
        # idempotent); the field kinds are simply rederived.
        d, denv, idx = mu_parts(goal)
        for ctag, fields, res in d['cons']:
            if ctag == t[1]:
                break
        else:
            raise TypeErr(f'no constructor {t[1]} in {d.get("name", "_")}')
        if len(t[2]) != len(fields):
            raise TypeErr(f'constructor {t[1]} arity mismatch')
        selfB = ('VMu', d, denv, ())
        fe, eargs, kinds = dict(denv), [], []
        for a, f in zip(t[2], fields):
            if f[0] == 'arg':
                Tv = eval_(f[2], fe)
            else:
                Tv = vapps(selfB, [eval_(i, fe) for i in f[2]])
            ea = check(ctx, env, l, a, Tv)
            fe[f[1]] = eval_(ea, env)
            eargs.append(ea)
            kinds.append(f[0])
        for g, r in zip(idx, res):
            if not conv(eval_(r, fe), g, l):
                raise TypeErr(f'constructor {t[1]}: result index mismatch')
        return ('con*', t[1], eargs, kinds)
    if tag == 'let':
        vT, ev = infer(ctx, env, l, t[2])
        x = t[1]
        eb = check({**ctx, x: vT}, {**env, x: eval_(ev, env)}, l,
                   t[3], goal)
        return ('let', x, ev, eb)
    T, et = infer(ctx, env, l, t)
    if not conv(T, goal, l):
        raise TypeErr('type mismatch: got '
                      f'{to_str(quote(T, l))}, want {to_str(quote(goal, l))}')
    return et


def mu_parts(goal):
    if goal[0] != 'VMu' or len(goal[3]) != len(goal[1]['indices']):
        raise TypeErr('expected a fully applied datatype')
    return goal[1], goal[2], list(goal[3])


def check_desc(ctx, env, l, d):
    """Check a data declaration; returns (universe level, elaborated desc).
    The elaborated dict is created up front so the self-type value can
    reference it (desc identity is type identity)."""
    ed = {'name': d.get('name', '_'), 'indices': [], 'cons': [],
          '_fv': frozenset(desc_fvs_raw(d))}
    lev = 0
    ictx, ienv, il = dict(ctx), dict(env), l
    for nm, T in d['indices']:
        li, eT = infer_type(ictx, ienv, il, T)
        lev = max(lev, li)
        ed['indices'].append((nm, eT))
        ictx[nm] = eval_(eT, ienv)
        ienv[nm] = vvar(il)
        il += 1
    selfB = ('VMu', ed, env, ())
    for tag, fields, res in d['cons']:
        fctx, fenv, fl = dict(ctx), dict(env), l
        efs = []
        for f in fields:
            if f[0] == 'arg':
                lf, eT = infer_type(fctx, fenv, fl, f[2])
                lev = max(lev, lf)
                Tv = eval_(eT, fenv)
                efs.append(('arg', f[1], eT))
            else:
                eIs = check_indices(fctx, fenv, fl, f[2], ed, env)
                Tv = vapps(selfB, [eval_(i, fenv) for i in eIs])
                efs.append(('rec', f[1], eIs))
            fctx[f[1]] = Tv
            fenv[f[1]] = vvar(fl)
            fl += 1
        eres = check_indices(fctx, fenv, fl, res, ed, env)
        ed['cons'].append((tag, efs, eres))
    return lev, ed


def check_indices(ctx, env, l, terms, ed, denv):
    """Check terms against ed's index telescope (types close over denv)."""
    if len(terms) != len(ed['indices']):
        raise TypeErr(f'{ed.get("name", "_")}: index arity mismatch')
    e, out = dict(denv), []
    for tm, (nm, T) in zip(terms, ed['indices']):
        et = check(ctx, env, l, tm, eval_(T, e))
        e[nm] = eval_(et, env)
        out.append(et)
    return out


def terminal_level_v(tv, l):
    """The universe a Pi-chain value lands in; TypeErr otherwise."""
    k = l + 4096
    while tv[0] == 'VPi':
        tv = capply(tv[1], tv[3], vvar(k))
        k += 1
    if tv[0] != 'VU':
        raise TypeErr('motive must target a universe')
    return tv[1]


def motive_level(ctx, env, l, m, d, denv, selfB):
    """The motive's target universe, derived rather than annotated.
    Peel the motive's lams through the index-and-scrutinee telescope
    (whose types are known from the scrutinee's datatype before any
    level is needed), then infer what remains; the level is the
    terminal universe of that inferred type. Handles full-arity lams
    (the generated shape), eta-short lams with inferable bodies, and
    non-lam motives (variables, ascriptions, spines) uniformly."""
    e, fctx, fenv, fl = dict(denv), dict(ctx), dict(env), l
    acc = []
    i = 0
    while m[0] == 'lam' and i < len(d['indices']) + 1:
        if i < len(d['indices']):
            nm, T = d['indices'][i]
            Tv = eval_(T, e)
        else:
            Tv = vapps(selfB, acc)
        xv = vvar(fl)
        if i < len(d['indices']):
            e[d['indices'][i][0]] = xv
            acc.append(xv)
        fctx[m[1]] = Tv
        fenv[m[1]] = xv
        fl += 1
        m = m[2]
        i += 1
    T, _ = infer(fctx, fenv, fl, m)
    return terminal_level_v(T, fl)


def infer_elim(ctx, env, l, t):
    _, s, m, cases = t
    sT, es = infer(ctx, env, l, s)
    d, denv, idx = mu_parts(sT)
    selfB = ('VMu', d, denv, ())
    lev = motive_level(ctx, env, l, m, d, denv, selfB)

    def motive_ty(i, e, acc):
        if i == len(d['indices']):
            return ('VPi', 'x', vapps(selfB, acc), lambda _v: ('VU', lev))
        nm, T = d['indices'][i]
        return ('VPi', nm, eval_(T, e),
                lambda v, i=i, e=e, nm=nm, acc=acc:
                    motive_ty(i + 1, {**e, nm: v}, acc + [v]))

    em = check(ctx, env, l, m, motive_ty(0, dict(denv), []))
    Pv = eval_(em, env)
    tags = {c[0] for c in d['cons']}
    if set(cases) != tags:
        raise TypeErr(f'elim cases {sorted(cases)} != constructors '
                      f'{sorted(tags)}')
    ecases = {}
    for ctag, fields, res in d['cons']:
        ct = case_type(denv, selfB, Pv, ctag, fields, res)
        ecases[ctag] = check(ctx, env, l, cases[ctag], ct)
    return vapps(Pv, idx + [eval_(es, env)]), ('elim', es, em, ecases)


def case_type(denv, selfB, Pv, ctag, fields, res):
    """The type of the elim case for a constructor: fields (with an
    induction hypothesis after each recursive one), then the motive at
    the constructor's result indices and the rebuilt constructor."""
    kinds = [f[0] for f in fields]

    def go(i, fe, vals):
        if i == len(fields):
            idxVs = [eval_(r, fe) for r in res]
            return vapps(Pv, idxVs + [('VCon', ctag, vals, kinds)])
        f = fields[i]
        if f[0] == 'arg':
            return ('VPi', f[1], eval_(f[2], fe),
                    lambda v, i=i, f=f, fe=fe, vals=vals:
                        go(i + 1, {**fe, f[1]: v}, vals + [v]))
        idxVs = [eval_(x, fe) for x in f[2]]
        return ('VPi', f[1], vapps(selfB, idxVs),
                lambda v, i=i, f=f, fe=fe, vals=vals, idxVs=idxVs:
                    ('VPi', f[1] + '.ih', vapps(Pv, idxVs + [v]),
                     lambda _ih, v=v, i=i, f=f, fe=fe, vals=vals:
                        go(i + 1, {**fe, f[1]: v}, vals + [v])))

    return go(0, dict(denv), [])


# ---------------------------------------------------------------------------
# Description length: one node per construct. A data declaration costs the
# sum of its parts -- types are charged like any other term.
# ---------------------------------------------------------------------------

def count_nodes(t):
    tag = t[0]
    if tag in ('var', 'u'):
        return 1
    if tag == 'pi':
        return 1 + count_nodes(t[2]) + count_nodes(t[3])
    if tag == 'lam':
        return 1 + count_nodes(t[2])
    if tag == 'app':
        return 1 + count_nodes(t[1]) + count_nodes(t[2])
    if tag == 'let':
        return 1 + count_nodes(t[2]) + count_nodes(t[3])
    if tag == 'the':
        return 1 + count_nodes(t[1]) + count_nodes(t[2])
    if tag in ('con', 'con*'):
        return 1 + sum(count_nodes(a) for a in t[2])
    if tag == 'elim':
        return (1 + count_nodes(t[1]) + count_nodes(t[2])
                + sum(count_nodes(c) for c in t[3].values()))
    if tag == 'mu':
        d = t[1]
        n = 1
        for _nm, T in d['indices']:
            n += 1 + count_nodes(T)
        for _tag, fields, res in d['cons']:
            n += 1
            for f in fields:
                if f[0] == 'arg':
                    n += 1 + count_nodes(f[2])
                else:
                    n += 1 + sum(count_nodes(i) for i in f[2])
            n += sum(count_nodes(r) for r in res)
        return n
    raise TypeErr(f'bad term {t!r}')


# ---------------------------------------------------------------------------
# Printing. Constructor chains that look like numerals print as numerals.
# ---------------------------------------------------------------------------

def as_nat(t):
    n = 0
    while t[0] in ('con', 'con*'):
        if t[1] == 'zero' and not t[2]:
            return n
        if t[1] == 'suc' and len(t[2]) == 1:
            n += 1
            t = t[2][0]
        else:
            return None
    return None


def to_str(t):
    tag = t[0]
    if tag == 'var':
        return t[1]
    if tag == 'u':
        return f'U{t[1]}'
    if tag == 'pi':
        if t[1] in term_fvs(t[3]):
            return f'(pi ({t[1]} {to_str(t[2])}) {to_str(t[3])})'
        return f'(-> {to_str(t[2])} {to_str(t[3])})'
    if tag == 'lam':
        ps = []
        while t[0] == 'lam':
            ps.append(t[1])
            t = t[2]
        return f'(lam ({" ".join(ps)}) {to_str(t)})'
    if tag == 'app':
        sp = []
        while t[0] == 'app':
            sp.append(t[2])
            t = t[1]
        return '(' + ' '.join(to_str(x) for x in [t] + sp[::-1]) + ')'
    if tag == 'let':
        return f'(let ({t[1]} {to_str(t[2])}) {to_str(t[3])})'
    if tag == 'the':
        return f'(the {to_str(t[1])} {to_str(t[2])})'
    if tag in ('con', 'con*'):
        n = as_nat(t)
        if n is not None:
            return str(n)
        if not t[2]:
            return t[1]
        return f'({t[1]} ' + ' '.join(to_str(a) for a in t[2]) + ')'
    if tag == 'elim':
        cs = ' '.join(f'({tg} => {to_str(c)})'
                      for tg, c in sorted(t[3].items()))
        return f'(elim {to_str(t[1])} {to_str(t[2])} {cs})'
    if tag == 'mu':
        d = t[1]
        ix = ' '.join(f'({nm} {to_str(T)})' for nm, T in d['indices'])
        cs = []
        for ctag, fields, res in d['cons']:
            fs = []
            for f in fields:
                if f[0] == 'arg':
                    fs.append(f'({f[1]} {to_str(f[2])})')
                else:
                    ii = ' '.join(to_str(i) for i in f[2])
                    fs.append(f'({f[1]} rec{" " if ii else ""}{ii})')
            r = ''.join(' ' + to_str(x) for x in res)
            cs.append(f'({ctag} {" ".join(fs)}{" ->" + r if r else ""})'
                      if fs or r else f'({ctag})')
        hdr = f'(data {d.get("name", "_")}'
        if ix:
            hdr += f' [{ix}]'
        return hdr + ' ' + ' '.join(cs) + ')'
    raise TypeErr(f'bad term {t!r}')
