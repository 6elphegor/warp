#!/usr/bin/env python3
"""Kernel and prelude tests for Warp."""

from kernel import (check, infer, infer_type, eval_, conv, quote, to_str,
                    count_nodes, TypeErr, set_fuel)
from prelude import (CTX, ENV, V, ap, lam, pi, arrow, U0, nat, elim,
                     let_, check_top, eval_top, norm_top)

set_fuel(10 ** 8)
PASS = []


def ok(name, cond=True):
    assert cond, name
    PASS.append(name)


def rejects(name, term, goal):
    try:
        check_top(term, goal)
    except TypeErr:
        PASS.append(name)
        return
    raise AssertionError(f'{name}: should have been rejected')


NatT = V('Nat')

# --- computation -------------------------------------------------------

ok('add 2 3 = 5',
   conv(eval_top(check_top(ap('add', nat(2), nat(3)), NatT)),
        eval_top(check_top(nat(5), NatT)), 0))

ok('mul 3 4 = 12',
   conv(eval_top(check_top(ap('mul', nat(3), nat(4)), NatT)),
        eval_top(check_top(nat(12), NatT)), 0))

ok('not true = false',
   to_str(norm_top(ap('not', ('con', 'true', [])), V('Bool'))) == 'false')

ok('leq 2 3 = true',
   to_str(norm_top(ap('leq', nat(2), nat(3)), V('Bool'))) == 'true')

ok('leq 3 3 = true',
   to_str(norm_top(ap('leq', nat(3), nat(3)), V('Bool'))) == 'true')

ok('leq 4 3 = false',
   to_str(norm_top(ap('leq', nat(4), nat(3)), V('Bool'))) == 'false')

# --- let: transparent local definitions ---------------------------------

ok('let k = add 2 2 in add k k = 8',
   to_str(norm_top(let_('k', ap('add', nat(2), nat(2)),
                        ap('add', V('k'), V('k'))), NatT)) == '8')

ok('let costs 1 + value + body',
   count_nodes(let_('k', nat(2), ap('add', V('k'), V('k'))))
   == 1 + count_nodes(nat(2)) + count_nodes(ap('add', V('k'), V('k'))))

# transparency: the pair's second field checks at Id Nat k 2, which
# only holds definitionally because k is bound to its *value* (a
# neutral binding would leave the endpoints inconvertible)
ok('let is transparent: refl sees k = add 1 1 = 2',
   check_top(let_('k', ap('add', nat(1), nat(1)),
                  ('con', 'pair', [V('k'), ('con', 'refl', [])])),
             ap('Sig', NatT,
                lam('n', ap('Id', NatT, V('n'), nat(2))))) is not None)

# let in checking position: the body is a lambda (needs a goal type)
ok('let body may be a lambda',
   check_top(let_('k', ap('add', nat(1), nat(2)),
                  lam('n', ap('add', V('k'), V('n')))),
             arrow(NatT, NatT)) is not None)

# the bound value must be inferable: a bare constructor is rejected
rejects('let of a bare constructor rejected (value must be inferable)',
        let_('k', nat(3), ap('add', V('k'), V('k'))), NatT)

# --- definitional equality inside types: refl proves 2+2=4 -------------

ok('refl : Id Nat (add 2 2) 4',
   check_top(('con', 'refl', []),
             ap('Id', NatT, ap('add', nat(2), nat(2)), nat(4))) is not None)

rejects('refl : Id Nat 2 3 rejected',
        ('con', 'refl', []), ap('Id', NatT, nat(2), nat(3)))

# --- J in action: sym, trans, cong compute ------------------------------

ok('sym refl computes to refl',
   to_str(norm_top(ap('sym', NatT, nat(1), nat(1), ('con', 'refl', [])),
                   ap('Id', NatT, nat(1), nat(1)))) == 'refl')

ok('cong suc on refl',
   to_str(norm_top(
       ap('cong', NatT, NatT, lam('k', ('con', 'suc', [V('k')])),
          nat(2), nat(2), ('con', 'refl', [])),
       ap('Id', NatT, nat(3), nat(3)))) == 'refl')

# --- Sigma -------------------------------------------------------------

sig23 = ('con', 'pair', [nat(2), nat(3)])
constNat = lam('_a', NatT)
ok('pair 2 3 : Sig Nat (const Nat)',
   check_top(sig23, ap('Sig', NatT, constNat)) is not None)
ok('fst (pair 2 3) = 2',
   to_str(norm_top(ap('fst', NatT, constNat, sig23), NatT)) == '2')

# dependent pair: a number together with a proof it equals 2
dep = ('con', 'pair', [nat(2), ('con', 'refl', [])])
ok('pair 2 refl : Sig Nat (\\n. Id Nat n 2)',
   check_top(dep, ap('Sig', NatT,
                     lam('n', ap('Id', NatT, V('n'), nat(2))))) is not None)

# --- Vec: indexed families with computed indices ------------------------


def vec(elts):
    t = ('con', 'nil', [])
    for i, x in enumerate(reversed(elts)):
        t = ('con', 'cons', [nat(i), x, t])
    return t


v2 = vec([nat(7), nat(8)])
v1 = vec([nat(9)])
ok('vec literal checks at its length',
   check_top(v2, ap('Vec', NatT, nat(2))) is not None)
rejects('vec literal rejected at wrong length',
        v2, ap('Vec', NatT, nat(3)))

appended = norm_top(ap('append', NatT, nat(2), nat(1), v2, v1),
                    ap('Vec', NatT, nat(3)))
ok('append [7,8] [9] = [7,8,9]',
   to_str(appended) == '(cons 2 7 (cons 1 8 (cons 0 9 nil)))')

# --- Fin ---------------------------------------------------------------

ok('fs (fz) : Fin 3',
   check_top(('con', 'fs', [nat(2), ('con', 'fz', [nat(1)])]),
             ap('Fin', nat(3))) is not None)
rejects('fz needs a positive bound', ('con', 'fz', [nat(0)]),
        ap('Fin', nat(0)))

# --- Empty and exfalso ---------------------------------------------------

ok('exfalso typechecks (defined in prelude)', 'exfalso' in CTX)

# --- open-term reasoning: add zero-right needs induction, zero-left free -

# (\n. add 0 n) is definitionally the identity...
ok('refl : Id Nat (add 0 k) k under binder',
   check_top(lam('k', ('con', 'refl', [])),
             pi([('k', NatT)],
                ap('Id', NatT, ap('add', nat(0), V('k')), V('k'))))
   is not None)
# ...but add k 0 = k is not definitional: refl alone must be rejected.
rejects('refl : Id Nat (add k 0) k rejected (needs induction)',
        lam('k', ('con', 'refl', [])),
        pi([('k', NatT)],
           ap('Id', NatT, ap('add', V('k'), nat(0)), V('k'))))

# ...and the actual induction proves it:
addz = lam('k', elim(V('k'),
                     lam('k2', ap('Id', NatT,
                                  ap('add', V('k2'), nat(0)), V('k2'))),
                     {'zero': ('con', 'refl', []),
                      'suc': lam('m ih',
                                 ap('cong', NatT, NatT,
                                    lam('z', ('con', 'suc', [V('z')])),
                                    ap('add', V('m'), nat(0)), V('m'),
                                    V('ih')))}))
ok('induction proves add k 0 = k',
   check_top(addz, pi([('k', NatT)],
                      ap('Id', NatT, ap('add', V('k'), nat(0)), V('k'))))
   is not None)

# --- the: type ascription makes checkable terms inferable ----------------

the_ = lambda T, t: ('the', T, t)  # noqa: E731

ok('the infers: (the Nat 3) : Nat',
   conv(infer(CTX, ENV, 0, the_(NatT, nat(3)))[0], ENV['Nat'], 0))

ok('the erases at evaluation',
   to_str(norm_top(the_(NatT, nat(3)), NatT)) == '3')

# a bare constructor is not a legal let value (see above); ascribed it is
ok('let of an ascribed constructor',
   to_str(norm_top(let_('k', the_(NatT, nat(3)),
                        ap('add', V('k'), V('k'))), NatT)) == '6')

# elim of a literal scrutinee: unwritable bare, writable ascribed
double2 = elim(the_(NatT, nat(2)), lam('_x', NatT),
               {'zero': nat(0),
                'suc': lam('k ih', ('con', 'suc', [('con', 'suc',
                                                    [V('ih')])]))})
ok('elim of an ascribed literal computes',
   to_str(norm_top(double2, NatT)) == '4')

# an ascribed lambda heads a spine (redex spellings become writable)
ok('ascribed lambda applies',
   to_str(norm_top(ap(the_(arrow(NatT, NatT), lam('n', V('n'))), nat(3)),
                   NatT)) == '3')

ok('the costs 1 + type + term',
   count_nodes(the_(NatT, nat(3))) == 1 + 1 + count_nodes(nat(3)))

eth = infer(CTX, ENV, 0, the_(NatT, nat(2)))[1]
ok('the elaboration keeps the annotation and re-infers',
   eth[0] == 'the' and infer(CTX, ENV, 0, eth) is not None)

rejects('the rejects a mistyped payload', ('con', 'true', []), NatT)
try:
    infer(CTX, ENV, 0, the_(NatT, ('con', 'true', [])))
    raise AssertionError('the Nat true should be rejected')
except TypeErr:
    ok('(the Nat true) rejected')

# --- generativity and mismatch rejections --------------------------------

rejects('Bool literal is not a Nat', ('con', 'true', []), NatT)
rejects('applying a Nat', ap(nat(2), nat(3)), NatT)

# --- universes -----------------------------------------------------------

ok('Nat : U0', conv(infer(CTX, ENV, 0, NatT)[0], ('VU', 0), 0))
ok('U0 : U1', conv(infer(CTX, ENV, 0, U0)[0], ('VU', 1), 0))
lev, _ = infer_type(CTX, ENV, 0, pi([('A', U0)], arrow(V('A'), V('A'))))
ok('pi (A : U0) A -> A lives in U1', lev == 1)

# --- proof enumeration: sym and trans discovered from bare goals --------

from generate import (root_scope, parse_goal, enumerate_goal,  # noqa: E402
                      enum_lets, count_uses)

sc = root_scope([])
for name, goal in [
        ('sym', '(pi (a Nat) (pi (b Nat) (-> (Id Nat a b) (Id Nat b a))))'),
        ('trans', '(pi (a Nat) (pi (b Nat) (pi (c Nat) '
                  '(-> (Id Nat a b) (Id Nat b c) (Id Nat a c)))))')]:
    _, eg = infer_type(sc.ctx, sc.env, 0, parse_goal(goal))
    gv = eval_(eg, sc.env)
    res = list(enumerate_goal(sc, gv, 1, 14))
    ok(f'enumerator discovers {name}',
       bool(res) and 'elim' in to_str(res[0][0]))

# --- sharing: the let production emits maximal-sharing forms only -------

ok('goal-language let parses and computes',
   to_str(norm_top(parse_goal('(let (k (add 2 2)) (mul k k))'),
                   NatT)) == '16')

ok('goal-language the parses and computes',
   to_str(norm_top(parse_goal('(let (k (the Nat 3)) (add k k))'),
                   NatT)) == '6')

sc_add = root_scope(['add'])
lets = list(enum_lets(sc_add, ENV['Nat'], 11))
ok('enumerator proposes lets', bool(lets))
ok('bound values are non-variables, bound vars used at least twice',
   all(t[2][0] != 'var' and count_uses(t[3], t[1]) >= 2 for t in lets))
ok('an enumerated let typechecks at the root',
   check_top(lets[0], NatT) is not None)

# --- goal-local datatypes: registration preserves identity --------------
# Generative descs quote to structural copies unless registered, so
# without registration the enumerator can never synthesize a motive
# targeting a goal-local datatype (elim *into* it is unreachable).

from generate import register_local_data, sample_desc  # noqa: E402
import random  # noqa: E402

sc_loc = root_scope([])
_, eg = infer_type(sc_loc.ctx, sc_loc.env, 0, parse_goal(
    '(let (D (data Dir (north) (south) (east))) (-> D D))'))
register_local_data(eg, sc_loc)
gv = eval_(eg, sc_loc.env)
ok('registered local datatype quotes by its let name',
   '(-> D D)' == to_str(quote(gv, 0)))
res = [to_str(t) for t, _, _ in enumerate_goal(sc_loc, gv, 6, 8)]
ok('enumerator eliminates into a goal-local datatype',
   any('elim' in r for r in res))

sc_v = root_scope([])
_, egv = infer_type(sc_v.ctx, sc_v.env, 0, parse_goal(
    '(let (V (data VN ((n Nat)) (nil -> 0) '
    '(cons (k Nat) (x Nat) (xs rec k) -> (suc k)))) (-> (V 1) (V 1)))'))
ok('elaboration is idempotent (con* result indices re-check)',
   infer(sc_v.ctx, sc_v.env, 0, egv[2]) is not None)
register_local_data(egv, sc_v)
gvv = eval_(egv, sc_v.env)
ok('indexed local family round-trips readback',
   conv(eval_(check(sc_v.ctx, sc_v.env, 0, quote(gvv, 0), ('VU', 0)),
              sc_v.env), gvv, 0))
ok('indexed local family still enumerates',
   bool(list(enumerate_goal(sc_v, gvv, 2, 6))))

# --- forward mode: infer-direction construction -------------------------
# Every pair must re-check against its *printed* type, the stream must
# be joint-DL ordered, and the moves must reach applications, binder
# discharges, and Id theorems (each arriving with its proof).

from generate import forward_enumerate, forward_sample, type_head  # noqa: E402
import itertools  # noqa: E402

sc_fw = root_scope(['Nat', 'Bool', 'not'])
fpairs = forward_enumerate(sc_fw, 10, depth=2)
ok('forward table is nonempty', bool(fpairs))
ok('forward pairs are joint-DL ordered',
   all(a.dl <= b.dl for a, b in zip(fpairs, fpairs[1:])))
for e in fpairs:
    _, eT = infer_type(sc_fw.ctx, sc_fw.env, 0, e.qT)
    check(sc_fw.ctx, sc_fw.env, 0, e.t, eval_(eT, sc_fw.env))
ok('every forward pair re-checks against its printed type')
ok('forward reaches applications',
   any(e.t[0] == 'app' for e in fpairs))
ok('forward discharges lambdas with their Pi read off',
   any(e.t[0] == 'lam' and e.qT[0] == 'pi' for e in fpairs))
ok('forward reaches eliminations',
   any(e.t[0] == 'elim' for e in forward_enumerate(sc_fw, 11, depth=1)))

sc_th = root_scope(['Nat', 'add', 'Id'])
th = [e for e in forward_enumerate(sc_th, 11, depth=0)
      if type_head(e.qT) == 'Id']
ok('forward mines Id theorems with proofs attached',
   any(e.t == ('con', 'refl', []) for e in th))

fs = list(itertools.islice(
    forward_sample(root_scope(['Nat', 'Bool', 'not']),
                   random.Random(7), 12), 20))
ok('forward sampling lands moves', len(fs) == 20)
ok('sampled pairs re-check against their printed types',
   all(check(CTX, ENV, 0, e.t,
             eval_(infer_type(CTX, ENV, 0, e.qT)[1], ENV)) is not None
       for e in fs))

# the sampler's invented types get the same treatment (--inhabit path);
# an indexed desc types at index -> U0, so round-trip at its own type
sc_s = root_scope(['Nat', 'Bool'])
dt, _ivs = sample_desc(sc_s, random.Random(0))
dTv, edt = infer(sc_s.ctx, sc_s.env, 0, dt)
register_local_data(edt, sc_s)
dv = eval_(edt, sc_s.env)
ok('sampled datatype survives a readback round-trip',
   conv(eval_(check(sc_s.ctx, sc_s.env, 0, quote(dv, 0), dTv),
              sc_s.env), dv, 0))

# --- coverage: generated corpora span the whole term grammar ------------
# LANGUAGE.md's term grammar is ten constructs. Backward sampling,
# forward sampling, and the respeller must jointly emit every one -- a
# construct missing from this corpus is a construct an LLM trained on
# the generated data would never see. Declaration features (index
# telescopes, indexed rec fields, dependent fields, result indices) are
# covered by the *context*: a serialized training example carries its
# scope's declarations, so the prelude's are checked here.

import prelude  # noqa: E402
from generate import sample_goal  # noqa: E402
from respell import respell, sites, free_vars  # noqa: E402

GRAMMAR = {'var', 'u', 'pi', 'lam', 'app', 'let', 'the', 'mu', 'con',
           'elim'}
crng = random.Random(2)
tags = set()


def add_tags(t):
    for _, s in sites(t):
        tags.add(s[0])


sc_bw = root_scope(['Nat', 'add'])
_, eg = infer_type(sc_bw.ctx, sc_bw.env, 0, parse_goal('(-> Nat Nat)'))
gv_fn = eval_(eg, sc_bw.env)
bw = [sample_goal(sc_bw, gv_fn, crng, 8, 6.0, 24)[0] for _ in range(25)]
for t in bw:
    add_tags(t)

sc_ty = root_scope(['Nat', 'Bool'])
for goal, n in [('U0', 12), ('U1', 4)]:
    _, eg = infer_type(sc_ty.ctx, sc_ty.env, 0, parse_goal(goal))
    gvu = eval_(eg, sc_ty.env)
    for _ in range(n):
        add_tags(sample_goal(sc_ty, gvu, crng, 3, 5.0, 20)[0])

for e in itertools.islice(
        forward_sample(root_scope(['Nat', 'Bool', 'not']),
                       random.Random(5), 12), 25):
    add_tags(e.t)
    add_tags(e.qT)

got = {}
for kind in ('the-root', 'the-in', 'let', 'beta'):
    for t in bw:
        r = respell(sc_bw, t, gv_fn, crng, kind=kind)
        if r:
            got[kind] = r[0]
            add_tags(r[0])
            break
ok('respeller lands every rewrite kind', len(got) == 4)
ok('respelled root ascription', got['the-root'][0] == 'the')
lt = got['let']
ok('respelled let is single-use (generator lets are >= 2 uses)',
   lt[0] == 'let' and count_uses(lt[3], lt[1]) == 1)
bt = got['beta']
ok('respelled beta: redex headed by an ascribed lambda',
   bt[0] == 'app' and bt[1][0] == 'the' and bt[1][2][0] == 'lam')

missing = GRAMMAR - tags
ok('corpus covers all ten grammar constructs', not missing)

feats = set()


def walk_feats(t, out):
    if isinstance(t, tuple):
        if t and t[0] == 'mu' and isinstance(t[1], dict):
            d = t[1]
            if d['indices']:
                out.add('index-telescope')
            for _tg, fields, res in d['cons']:
                if res:
                    out.add('result-indices')
                earlier = set()
                for f in fields:
                    if f[0] == 'rec' and f[2]:
                        out.add('indexed-rec')
                    if f[0] == 'arg' and free_vars(f[2]) & earlier:
                        out.add('dependent-field')
                    earlier.add(f[1])
        for sub in t[1:]:
            walk_feats(sub, out)
    elif isinstance(t, list):
        for s in t:
            walk_feats(s, out)
    elif isinstance(t, dict):
        for s in t.values():
            walk_feats(s, out)


for _nm, _ty2, _etm2 in prelude.DEFS:
    if _etm2 is not None:
        walk_feats(_etm2, feats)
ok('context declarations cover indexed-family syntax',
   {'index-telescope', 'result-indices', 'indexed-rec',
    'dependent-field'} <= feats)

# generated declarations themselves must exercise the same syntax now
# that sample_desc routes its parts through the term sampler
from generate import Fail, Exhausted, STEPS  # noqa: E402

gen_feats = set()
sc_d = root_scope(['Nat', 'Bool', 'Fin'])
drng = random.Random(3)
made = 0
STEPS[0] = 10 ** 9
for _ in range(120):
    try:
        dt2, _ = sample_desc(sc_d, drng)
        infer(sc_d.ctx, sc_d.env, 0, dt2)
    except (Fail, Exhausted, TypeErr):
        continue
    made += 1
    walk_feats(dt2, gen_feats)
ok('sampled declarations typecheck at their own types', made >= 60)
ok('generated declarations exercise indexed-family syntax',
   {'index-telescope', 'result-indices', 'indexed-rec',
    'dependent-field'} <= gen_feats)

# --- forward streaming and iterative deepening --------------------------
# stream() must yield exactly the closure, resumably; raising the cap
# must reach exactly what a fresh table at the higher cap reaches (cap
# rejections must not poison the seen/tried caches).

from generate import FTable, forward_stream  # noqa: E402


def fkeys(es):
    return {(to_str(e.t), to_str(e.qT)) for e in es}


sc_st = root_scope(['Nat', 'Bool', 'not'])
fresh10 = fkeys(forward_enumerate(sc_st, 10, depth=2))
tab = FTable(sc_st, 8, 2)
band8 = list(tab.stream())
ok('stream() yields exactly the closed table',
   fkeys(band8) == fkeys(tab.entries)
   and len(band8) == len(tab.entries))
ok('streamed table matches a fresh cap-8 enumeration',
   fkeys(band8) == fkeys(forward_enumerate(sc_st, 8, depth=2)))
tab.raise_cap(10)
band10 = list(tab.stream())
ok('cap raise closes to exactly the fresh cap-10 table',
   fkeys(tab.entries) == fresh10)
ok('the resumed stream yields only the new band, no repeats',
   fkeys(band8) | fkeys(band10) == fresh10
   and not fkeys(band8) & fkeys(band10))
early = list(itertools.islice(forward_stream(sc_st, 10, depth=2), 6))
ok('forward_stream stops early on demand', len(early) == 6)
ok('early-streamed pairs re-check against their printed types',
   all(check(sc_st.ctx, sc_st.env, 0, e.t,
             eval_(infer_type(sc_st.ctx, sc_st.env, 0, e.qT)[1],
                   sc_st.env)) is not None for e in early))

print(f'{len(PASS)} tests passed')
for p in PASS:
    print(f'  ok {p}')
