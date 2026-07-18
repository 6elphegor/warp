# warpgen

Rust data generator for Warp (type, term) pairs, built for LLM
training pipelines. A faithful port of the Python reference
(`../kernel.py`, `../generate.py`, `../respell.py`) — same kernel
semantics, same printed syntax byte for byte — at corpus speed
(~8k records/sec release-mode on small scopes, vs ~1/sec for the
Python pipeline).

## The three pipeline phases it serves

**1. Cross-entropy pretraining on (type, term).**

    cargo build --release
    ./target/release/warpgen batch \
        --goals '(-> Nat Nat);U0;(Id Nat (add 2 2) 4)' \
        --use add,mul,Nat,Bool \
        --n 100000 --seed 1 --respell 0.15 \
        --backward-weight 0.6 --forward-weight 0.4 \
        --out corpus.jsonl

Each line is `{"type": ..., "term": ..., "dl": ..., "source": ...}`.
Backward records condition on the listed goals; forward records are
hindsight-relabeled pairs whose types fell out of construction
(`--theorems` keeps only Id-typed ones — theorems with proofs).
`--respell` re-spells that fraction of records through the erased
syntax (`the`, single-use lets, redexes under ascribed lambdas) so the
model sees the checkable spellings normal forms never contain. Every
emitted record is round-trip verified: it re-parses and re-checks, so
the corpus is oracle-consistent by construction. Corpora are fully
deterministic in `--seed`.

**2. Evaluation: supply types, check produced terms.**

    ./target/release/warpgen check \
        --type '(-> Nat Nat)' --term '(lam (x) x)'    # "ok", exit 0

Batch form for an eval harness — one `TYPE\tTERM` per line on stdin,
one `ok`/`fail<TAB>reason` per line out:

    paste types.txt preds.txt | ./target/release/warpgen check --stdin

**3. RL with a type generator.** The generator model's types arrive as
text; `warpgen check` is the term-validity reward. The library side
(`batch::oracle`, `batch::entropy_reward`) exposes the same as
functions: `entropy_reward(successes, attempts)` is the binary entropy
of the solver's success rate — 1.0 at 50% solve rate, 0 at always /
never solved — which is the "reward types the solver half-solves"
objective. Wire it as: sample K solver attempts per generated type,
count oracle passes, reward the type generator with the entropy.

## Term surface

The s-expression syntax of `LANGUAGE.md` / the Python printer:
`(-> A B)`, `(pi (x A) B)`, `(lam (x ...) e)`, `(let (x v) e)`,
`(the T e)`, `(f a b)`, integer literals for Nat,
`(con c e ...)`, `(elim s P (tag => case) ...)`,
`(data Name [((i T) ...)] (c (x T) ... (r rec i ...) [-> idx ...]) ...)`.
Elim's motive-target universe is derived from the motive by the
kernel, so the printed syntax round-trips completely. Both parsers
(Rust and Python) accept the same language.

## Cross-checking against the Python reference

    ./crosscheck.sh

Generates a mixed Rust corpus and checks every record in the Python
kernel, then enumerates a Python forward table and checks every pair
in the Rust kernel. Run it after touching either kernel.

## Layout

    src/kernel.rs    NbE evaluator, conversion, bidirectional checker,
                     generative descs, DL, printer (matches Python)
    src/prelude.rs   Unit/Empty/Bool/Nat/Sig/Id/List/Vec/Fin + programs
    src/scope.rs     scopes, goal-local datatype hoisting
    src/parse.rs     the term surface parser (model output arrives here)
    src/backward.rs  goal-directed enumeration + sampling (DL prior,
                     motive synthesis, maximal-sharing lets, sampled
                     indexed data declarations)
    src/forward.rs   FTable: infer-direction construction, lossless
                     cap raising, random walk
    src/respell.rs   meaning-preserving rewrites into erased syntax
    src/batch.rs     Mixer (interleaved sources, dedup, round-trip
                     filter, JSONL), oracle, entropy_reward
    src/main.rs      CLI: batch / check / enumerate / selftest
    src/tests.rs     cargo test — kernel + generator invariants

Notes for pipeline integration: the realized source mix drifts from
the configured weights because dedup rejects backward collisions more
often on small goals — check the `source` field histogram and adjust
weights if the ratio matters. `Mixer` is single-threaded (kernel
values are `Rc`); for parallel generation run one process per shard
with distinct seeds, which is also the reproducible setup.
