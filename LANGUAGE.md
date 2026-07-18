# Warp — a dependently typed language for enumerating inhabitants

Warp is Weft's successor and everything else hangs on it. Where Weft
asks "which total functions are definable?", Warp asks the general
question: **given any type, enumerate or sample its inhabitants under a
simplicity prior.** Types include user-defined datatypes, function
types, dependent pairs, and propositional equalities, so the same
machinery that samples `Nat -> Nat` cheaply performs theorem proving
when the goal is a theorem — slowly, which is what theorem proving
deserves and exactly what was ordered. Data declarations are terms, so
the prior extends to *types*: the sampler can draw a datatype and then
draw inhabitants, functions, or proofs over it.

The kernel is Martin-Löf type theory reduced to one binder family and
one data mechanism: **Pi, a predicative universe hierarchy, and mu over
constructor declarations, with a single generic eliminator.** There is
no datatype schema in the trusted base, no positivity checker, no
termination checker, and no primitive equality: Unit, Empty, Bool, Nat,
Sigma, Id, List, Vec, Fin are library declarations (prelude.py), and
Id's J is literally its instance of the generic eliminator. Weft embeds
as a fragment — its `rec` is the eliminator at Nat, its `Z x B` pairs
are two-field constructors — and Weft's per-digit literal rule stops
being a stipulation: numerals cost what their representation costs,
unary Nat is honestly expensive, and positional numerals are a
user-definable datatype. Representation price is a modelling choice.

## Core calculus

### Terms

Types are terms; there is no separate type grammar.

    e ::= x
        | U l                      universe, l = 0, 1, ...; U l : U (l+1)
        | (pi (x A) B)             dependent function type
        | (lam (x) e)              unannotated; checked against a Pi
        | (e1 e2)                  application
        | (let (x e1) e2)          transparent local definition: e1 is
                                   inferred, x is bound to e1's value
        | (the T e)                type ascription: e checked at T,
                                   inferable; erased at evaluation
        | (mu D)                   a datatype — a first-class term
        | (con c e ...)            constructor application
        | (elim e P cases)         the generic dependent eliminator;
                                   the motive's target universe is
                                   derived from P, never written

A data declaration `D` consists of a name, an index telescope, and a
list of constructors, each a telescope of fields and a vector of result
indices:

    D      ::= name [x : A, ...] { c fields -> i ... ; ... }
    field  ::= (x : A)             ordinary field (A any type term)
             | (x : rec i ...)     recursive field at the given indices

Field types may depend on earlier fields; result indices are arbitrary
terms over the fields. That is the entire data mechanism.

### The three structural theorems are by construction

- **Strict positivity**: self-reference exists only as the `rec` field
  marker, so a non-positive declaration is unwritable. No checker.
- **Termination**: recursion exists only through `elim`, whose reducts
  are structurally smaller. No guard condition. Every program is total
  (strong normalization for eliminator-only MLTT with strictly positive
  families).
- **Consistency-relevant discipline**: universes are predicative
  (`U l : U (l+1)`, Pi at the max of its parts, no cumulativity), so
  theorem goals mean something: an inhabitant of an `Id` type is a
  proof, and the enumerator is a proof search.

### Typing highlights

- `(mu D) : A1 -> ... -> Ak -> U l` where `A1..Ak` is the index
  telescope and `l` the maximum universe of the index and field types.
- `(con c e ...)` checks against a fully applied datatype: fields check
  left to right (dependently), then the constructor's **result indices
  are compared definitionally with the goal's indices**. This is how
  `refl : Id A a a` exists at exactly the definitionally equal
  endpoints — Id is a library type and J is its induction principle,
  with the right computation rule, because `refl` is a `con`.
- `(elim s P cases)`: `s`'s type must be a fully applied datatype;
  the motive `P` abstracts the indices and the scrutinee and lands in
  some universe `U l`, with `l` *derived* from `P` (peel its lams
  through the index-and-scrutinee telescope, whose types are known
  from `s`'s datatype, and infer what remains) rather than annotated
  -- the level is recoverable, so the term never stores it and the
  printed syntax round-trips completely; each case abstracts the
  constructor's fields with an induction hypothesis following every
  recursive field, and returns the motive at the constructor's result
  indices and the rebuilt constructor.
- `(let (x e1) e2)`: `e1` is inferred (so a bare `lam` or `con` cannot
  be bound — bound values are spines and other inferable terms) and `x`
  is bound to `e1`'s **value**, not a fresh neutral. Definitional
  transparency is therefore free: the body's type may mention `x` and
  conversion sees through the definition without any delta-unfolding
  machinery. Evaluation substitutes the value, so `let` never survives
  readback.
- `(the T e)` is the standard bidirectional annotation rule: `T` is
  checked to be a type, `e` is checked against it, and the whole term
  **infers** at `T`. It is the mode-shift from checking to synthesis,
  so checking-only spellings become legal wherever inference is
  demanded: `(let (x (the T (lam ...))) ...)`, `(elim (the Nat 3) ...)`,
  an ascribed lambda heading a spine. Evaluation erases it — there is
  no ascription value, so it never survives readback — and it costs
  `1 + |T| + |e|` nodes, the same joint price as an external
  (type, term) pair.
- Conversion is untyped NbE-value comparison with eta for functions.
  Datatypes are **generative**: a datatype is its declaration's
  identity, so two textually identical `mu`s are distinct types. For a
  data engine this is a feature — sampled types are distinct goals even
  when isomorphic.

## Description length

One node per construct, including inside data declarations: a datatype
costs the sum of its parts, so the MDL prior prices type definitions
and terms with the same ruler. An `elim`'s motive is charged one node
when it is *derived* — synthesized by abstracting occurrences of the
scrutinee and its indices out of the goal, where the occurrence subset
is the only information — and its full size when free-form. There is
no literal loophole to
close: numerals are constructor trees (unary Nat literally costs n),
and cheaper numeral representations are datatypes the user can define —
what was a kernel stipulation in Weft (per-digit literals) is a
theorem about representation choice in Warp.

**Sharing enters the prior through `let`.** A repeated subterm can be
bound once and referenced by a one-node variable, so the measure moves
from tree size toward program (DAG) size — closer to
program-length complexity, where repeated substructure is cheap because
it can be named. This is the numeral argument again: `let` makes
sharing a representational option and the prior prefers whichever
spelling is shortest, rather than the tree spelling being stipulated.
The corollary is deliberate: deep self-similar terms (iterated doubling
through nested lets) describe objects of size `2^n` in `O(n)` nodes,
which is correct under program-length complexity — fuel, not term
size, guards evaluation.

## Sampling and enumeration

Any type is a goal. At each goal the productions are a finite syntactic
choice read off the goal's head:

- **Pi**: lambda (eta-long).
- **datatype**: its constructors (fields generated left to right
  against their dependent types, result indices checked definitionally
  — generate-and-check), variables of matching type, application spines
  of in-scope functions, and eliminations of in-scope data.
- **universe**: base types in scope, Pi types, and *fresh data
  declarations* — types are sampled data, the generality the language
  exists for.
- **any goal**: `let`, in **maximal-sharing form only** — the bound
  value is a non-variable inferable term (an application spine, partial
  applications included) bound transparently, and the body must use the
  variable at least twice. An unused let is dead code and a single-use
  let is always beaten by inlining, so the generator never emits a
  spelling that plain enumeration already covers; what remains is
  exactly the terms whose cheapest description shares a subterm. The
  body is enumerated with the definition's *value* in scope (memoized
  by definition, not just by type), so proofs may exploit the bound
  term definitionally.

Eliminations carry real dependent motives, so enumeration is genuine
proof enumeration. Motive candidates come from **goal abstraction** —
replace occurrences of the scrutinee and its index values in the goal
by fresh motive variables (the generalize-then-induct move; every
subset of the abstraction slots is a candidate, unsound ones filtered
by typechecking) — and, at larger description lengths, from free-form
enumeration at the motive type. The enumerator *discovers* `sym` and
`trans` as the textbook J-proofs from bare goals in milliseconds, and
proves `forall k. add k 0 = k` by induction (with a nested induction
and a J-rewrite of the induction hypothesis it found on its own) in
under a second.

Enumeration runs exhaustively in description-length order (the least
inhabitant of `Sig Nat (\n. Id Nat n 2)` is `(pair 2 refl)`);
sampling draws under a geometric DL prior with rejection on
ill-typedness and fuel exhaustion, so the realized distribution is the
MDL prior conditioned on typeability and feasibility, as in Weft.
Indexed goals make the constructor choice a unification problem; the
sampler deliberately stays first-order and rejects mismatches instead —
tractability where the goal is data, honest search where it is a
theorem. Spine heads are pruned when their saturated result head can
never match the goal, and enumeration memoizes per (goal, size, scope).

## Why this design

- **The elegance criterion is measured at the sampler, not the kernel.**
  Cedille has fewer rules, but its data are Church-encoded lambdas and
  enumeration becomes higher-order term search even at `Bool`. W-types
  make even data higher-order (children are functions from positions)
  and need funext for the standard eliminators. CIC's primitive schema
  is the complexity blob this kernel deletes: Coq's `match` typing,
  guard condition, and positivity checker — the three components with
  the soundness-bug history — are unrepresentable here rather than
  checked. What survives the cut is the smallest kernel whose canonical
  inhabitants of data goals are first-order constructor trees.
- **Descriptions over a primitive code structure, not levitation.** The
  full levitation programme (Desc as a datatype described by itself) is
  gorgeous and notoriously delicate; Warp keeps declarations as kernel
  structure, which is the pragmatic retreat that still internalizes
  the schema's *checking* by construction. Richer codes (indexed
  descriptions as first-class values) are the upgrade path.
- **Result-index equality at `con`, not equality codes.** Encoding
  index-targeting constructors with equality constraints requires Id
  before datatypes exist; checking result indices definitionally at
  `con` gives inductive families directly (Dybjer-style) and makes Id
  itself a one-constructor family whose eliminator is J.
- **Predicativity over `Type : Type`**: Girard/Hurkens would make every
  theorem "provable", poisoning enumeration semantics — an inconsistent
  data engine labels its proof datasets wrong. The cost (no impredicative
  encodings) is irrelevant here; datatypes are primitive-by-declaration.
- **Generative datatypes** keep conversion structural and cheap
  (identity plus closed-over values) and make sampled types distinct
  goals. Nominal identity is also what surface languages actually ship.
- **Known cliffs, deliberately deferred**: no Prop with proof
  irrelevance, no funext/propext/quotients (the Lean-shaped additions
  for verification at scale), no induction-recursion or
  induction-induction, no coinduction, no cumulativity, no floats.
  Each is an extension with a known design; none changes the kernel
  discipline. Classical axioms, when wanted, should be a per-dataset
  knob (they are constructors without computation rules — an enumerator
  will happily use any axiom in scope).

## Files

- `kernel.py` — terms, NbE evaluation, conversion, bidirectional
  checking, the generic eliminator, description length, printing.
- `prelude.py` — the library: finite types, Nat arithmetic, Sigma, Id
  (with sym/trans/cong), List, Vec (with append), Fin; all data
  declarations and eliminator programs.
- `generate.py` — the type-directed enumerator and sampler; any type
  is a goal, including universes.
- `tests.py` — kernel and prelude tests.
