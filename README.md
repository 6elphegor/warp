# Warp

A minimal dependently typed language whose purpose is to **enumerate or
sample the inhabitants of any type** under a simplicity prior. Data
goals are cheap; theorem goals are proof search. Successor to
[Weft](../weft); see `LANGUAGE.md` for the definition and rationale.

The kernel is Pi + predicative universes + mu over constructor
declarations with one generic eliminator. Sigma, Id (with J), Nat,
Vec — all library code. No positivity checker, no termination checker,
no primitive equality.

```sh
python3 tests.py

# enumerate inhabitants in description-length order
python3 generate.py --goal '(-> Nat Nat)' --enumerate 8 --use ''
python3 generate.py --goal '(Id Nat (add 2 2) 4)' --enumerate 1
python3 generate.py --goal '(Sig Nat (lam (n) (Id Nat n 2)))' --enumerate 1 --use ''

# proof enumeration: sym, trans, and an induction proof, discovered
python3 generate.py --goal '(pi (a Nat) (pi (b Nat) (-> (Id Nat a b) (Id Nat b a))))' --enumerate 1 --use ''
python3 generate.py --goal '(pi (k Nat) (Id Nat (add k 0) k))' --enumerate 1 --use 'Nat' --max-size 26

# sample under the MDL prior; sample *types*, then inhabit them
python3 generate.py --goal '(-> Nat Nat)' --samples 6 --seed 3
python3 generate.py --goal 'U0' --samples 6 --inhabit 2 --seed 11 --use 'Nat,Bool'
```
