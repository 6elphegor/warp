#!/usr/bin/env python3
"""Kernel and prelude tests for Warp."""

from kernel import (check, infer, infer_type, eval_, conv, quote, to_str,
                    count_nodes, TypeErr, set_fuel)
from prelude import (CTX, ENV, V, ap, lam, pi, arrow, U0, nat, elim,
                     check_top, eval_top, norm_top)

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

# --- generativity and mismatch rejections --------------------------------

rejects('Bool literal is not a Nat', ('con', 'true', []), NatT)
rejects('applying a Nat', ap(nat(2), nat(3)), NatT)

# --- universes -----------------------------------------------------------

ok('Nat : U0', conv(infer(CTX, ENV, 0, NatT)[0], ('VU', 0), 0))
ok('U0 : U1', conv(infer(CTX, ENV, 0, U0)[0], ('VU', 1), 0))
lev, _ = infer_type(CTX, ENV, 0, pi([('A', U0)], arrow(V('A'), V('A'))))
ok('pi (A : U0) A -> A lives in U1', lev == 1)

# --- proof enumeration: sym and trans discovered from bare goals --------

from generate import root_scope, parse_goal, enumerate_goal  # noqa: E402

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

print(f'{len(PASS)} tests passed')
for p in PASS:
    print(f'  ok {p}')
