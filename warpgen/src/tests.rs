//! Kernel, generator, and pipeline tests, mirroring ../tests.py where
//! the semantics overlap. Cross-checking against the Python
//! implementation's printed corpora lives in the shell (see
//! crosscheck.sh); these tests pin the Rust side's own invariants.

use crate::backward::*;
use crate::batch::*;
use crate::forward::*;
use crate::kernel::*;
use crate::parse::parse_goal;
use crate::prelude::*;
use crate::respell::{respell, RwKind};
use crate::rng::Rng;
use crate::scope::*;
use std::rc::Rc;

fn check_top(p: &Prelude, term: &Term, goal: &Term) -> R<Term> {
    let (_, ety) = infer_type(&p.ctx, &p.env, 0, goal)?;
    let tv = eval(&ety, &p.env)?;
    check(&p.ctx, &p.env, 0, term, &tv)
}

fn norm_top(p: &Prelude, term: &Term, goal: &Term) -> String {
    let et = check_top(p, term, goal).expect("check");
    to_str(&quote(&eval(&et, &p.env).unwrap(), 0, None).unwrap())
}

fn goal_value(sc: &Scope, src: &str) -> Value {
    let gt = parse_goal(src).expect("parse");
    let (_, eg) = infer_type(&sc.ctx, &sc.env, 0, &gt).expect("infer");
    eval(&eg, &sc.env).expect("eval")
}

#[test]
fn computation() {
    let p = prelude();
    assert_eq!(norm_top(&p, &apv("add", vec![nat(2), nat(3)]),
                        &v("Nat")), "5");
    assert_eq!(norm_top(&p, &apv("mul", vec![nat(3), nat(4)]),
                        &v("Nat")), "12");
    assert_eq!(norm_top(&p, &apv("not", vec![con("true", vec![])]),
                        &v("Bool")), "false");
    assert_eq!(norm_top(&p, &apv("leq", vec![nat(2), nat(3)]),
                        &v("Bool")), "true");
    assert_eq!(norm_top(&p, &apv("leq", vec![nat(4), nat(3)]),
                        &v("Bool")), "false");
}

#[test]
fn let_transparency() {
    let p = prelude();
    // refl sees k = add 1 1 = 2 through the definition
    let t = Term::Let(
        "k".into(),
        Rc::new(apv("add", vec![nat(1), nat(1)])),
        Rc::new(con("pair", vec![v("k"), con("refl", vec![])])));
    let goal = apv("Sig", vec![v("Nat"),
                               lam("n", apv("Id", vec![v("Nat"),
                                                       v("n"),
                                                       nat(2)]))]);
    assert!(check_top(&p, &t, &goal).is_ok());
    // a bare constructor is not a legal let value
    let bad = Term::Let("k".into(), Rc::new(nat(3)),
                        Rc::new(apv("add", vec![v("k"), v("k")])));
    assert!(check_top(&p, &bad, &v("Nat")).is_err());
}

#[test]
fn the_ascription() {
    let p = prelude();
    let t = parse_goal("(the Nat 3)").unwrap();
    let (tv, et) = infer(&p.ctx, &p.env, 0, &t).unwrap();
    let natv = eval(&v("Nat"), &p.env).unwrap();
    assert!(conv(&tv, &natv, 0).unwrap());
    assert!(matches!(et, Term::The(..)));
    assert_eq!(norm_top(&p, &t, &v("Nat")), "3");
    // ascribed lambda heads a spine
    let redex = parse_goal(
        "((the (-> Nat Nat) (lam (n) n)) 3)").unwrap();
    assert_eq!(norm_top(&p, &redex, &v("Nat")), "3");
    // elim of an ascribed literal computes
    let dbl = elim(Term::The(Rc::new(v("Nat")), Rc::new(nat(2))),
                   lam("_x", v("Nat")),
                   vec![("zero", nat(0)),
                        ("suc", lam("k ih",
                                    con("suc",
                                        vec![con("suc",
                                                 vec![v("ih")])])))]);
    assert_eq!(norm_top(&p, &dbl, &v("Nat")), "4");
}

#[test]
fn induction_addz() {
    let p = prelude();
    // refl alone rejected for add k 0 = k, induction accepted
    let goal = pi(vec![("k", v("Nat"))],
                  apv("Id", vec![v("Nat"),
                                 apv("add", vec![v("k"), nat(0)]),
                                 v("k")]));
    assert!(check_top(&p, &lam("k", con("refl", vec![])),
                      &goal).is_err());
    let proof = lam("k", elim(
        v("k"),
        lam("k2", apv("Id", vec![v("Nat"),
                                 apv("add", vec![v("k2"), nat(0)]),
                                 v("k2")])),
        vec![("zero", con("refl", vec![])),
             ("suc", lam("m ih", apv("cong", vec![
                 v("Nat"), v("Nat"),
                 lam("z", con("suc", vec![v("z")])),
                 apv("add", vec![v("m"), nat(0)]),
                 v("m"), v("ih")])))]));
    assert!(check_top(&p, &proof, &goal).is_ok());
}

#[test]
fn generativity() {
    let p = prelude();
    // two textually identical descs are distinct types
    let d1 = parse_goal("(data D (c))").unwrap();
    let d2 = parse_goal("(data D (c))").unwrap();
    let (_, e1) = infer(&p.ctx, &p.env, 0, &d1).unwrap();
    let (_, e2) = infer(&p.ctx, &p.env, 0, &d2).unwrap();
    let v1 = eval(&e1, &p.env).unwrap();
    let v2 = eval(&e2, &p.env).unwrap();
    assert!(!conv(&v1, &v2, 0).unwrap());
    assert!(conv(&v1, &v1, 0).unwrap());
}

#[test]
fn enumerator_discovers_sym() {
    let p = prelude();
    let sc = root_scope(&p, &[]);
    let gv = goal_value(&sc, "(pi (a Nat) (pi (b Nat) \
                              (-> (Id Nat a b) (Id Nat b a))))");
    let mut g = Gen::new();
    let mut found = Vec::new();
    enumerate_goal(&mut g, &sc, &gv, 1, 14, &mut |t, _, _| {
        found.push(to_str(t));
        false
    });
    assert!(!found.is_empty(), "sym not found");
    assert!(found[0].contains("elim"), "sym should use elim: {found:?}");
}

#[test]
fn enumerator_lets_maximal_sharing() {
    let p = prelude();
    let sc = root_scope(&p, &["add".to_string()]);
    let gv = goal_value(&sc, "Nat");
    let mut g = Gen::new();
    let mut lets = Vec::new();
    enumerate_goal(&mut g, &sc, &gv, usize::MAX, 11, &mut |t, _, _| {
        if let Term::Let(x, bv, b) = t {
            assert!(!matches!(**bv, Term::Var(_)));
            assert!(count_uses(b, x) >= 2);
            lets.push(t.clone());
        }
        true
    });
    assert!(!lets.is_empty(), "no lets enumerated");
}

#[test]
fn goal_local_datatypes() {
    let p = prelude();
    let mut sc = root_scope(&p, &[]);
    let gt = parse_goal(
        "(let (D (data Dir (north) (south) (east))) (-> D D))")
        .unwrap();
    let (_, eg) = infer_type(&sc.ctx, &sc.env, 0, &gt).unwrap();
    register_local_data(&eg, &mut sc, None);
    let gv = eval(&eg, &sc.env).unwrap();
    assert_eq!(to_str(&quote(&gv, 0, None).unwrap()), "(-> D D)");
    let mut g = Gen::new();
    let mut out = Vec::new();
    enumerate_goal(&mut g, &sc, &gv, 6, 8, &mut |t, _, _| {
        out.push(to_str(t));
        true
    });
    assert!(out.iter().any(|s| s.contains("elim")),
            "no elim into local datatype: {out:?}");
}

#[test]
fn forward_table_invariants() {
    let p = prelude();
    let sc = root_scope(&p, &["Nat".to_string(), "Bool".to_string(),
                              "not".to_string()]);
    let mut tab = FTable::new(sc.clone(), 10, 2);
    tab.close();
    assert!(!tab.entries.is_empty());
    // every pair re-checks against its printed type
    for e in &tab.entries {
        let (_, et) = infer_type(&sc.ctx, &sc.env, 0, &e.qt)
            .expect("printed type infers");
        let tv = eval(&et, &sc.env).unwrap();
        check(&sc.ctx, &sc.env, 0, &e.t, &tv)
            .expect("pair re-checks");
    }
    assert!(tab.entries.iter()
            .any(|e| matches!(e.t, Term::App(..))));
    assert!(tab.entries.iter()
            .any(|e| matches!(e.t, Term::Lam(..))
                 && matches!(e.qt, Term::Pi(..))));
}

#[test]
fn forward_reaches_elims_and_theorems() {
    let p = prelude();
    let sc = root_scope(&p, &["Nat".to_string(), "Bool".to_string(),
                              "not".to_string()]);
    let mut tab = FTable::new(sc, 11, 1);
    tab.close();
    assert!(tab.entries.iter()
            .any(|e| matches!(e.t, Term::Elim(..))),
            "no forward eliminations");

    let sc2 = root_scope(&p, &["Nat".to_string(), "add".to_string(),
                               "Id".to_string()]);
    let mut tab2 = FTable::new(sc2, 11, 0);
    tab2.close();
    assert!(tab2.entries.iter()
            .any(|e| type_head(&e.qt) == Some("Id")
                 && matches!(&e.t, Term::Con(tag, _) if tag == "refl")),
            "no Id theorems mined");
}

#[test]
fn forward_cap_raise_lossless() {
    let p = prelude();
    let sc = root_scope(&p, &["Nat".to_string(), "Bool".to_string(),
                              "not".to_string()]);
    let keys = |tab: &FTable| -> std::collections::HashSet<String> {
        tab.entries.iter()
            .map(|e| format!("{}|{}", to_str(&e.t), to_str(&e.qt)))
            .collect()
    };
    let mut fresh10 = FTable::new(sc.clone(), 10, 2);
    fresh10.close();
    let mut tab = FTable::new(sc, 8, 2);
    tab.close();
    let band8 = keys(&tab);
    let n8 = tab.entries.len();
    tab.raise_cap(10);
    tab.close();
    assert_eq!(keys(&tab), keys(&fresh10),
               "cap raise must reach exactly the fresh table");
    assert!(tab.entries.len() > n8);
    assert!(band8.is_subset(&keys(&tab)));
}

#[test]
fn forward_random_walk() {
    let p = prelude();
    let sc = root_scope(&p, &["Nat".to_string(), "Bool".to_string(),
                              "not".to_string()]);
    let mut tab = FTable::new(sc.clone(), 12, 2);
    let mut rng = Rng::new(7);
    let mut landed = 0;
    let mut misses = 0;
    while landed < 20 && misses < 5000 {
        match tab.random_step(&mut rng) {
            Some(i) => {
                landed += 1;
                let e = &tab.entries[i];
                let (_, et) = infer_type(&sc.ctx, &sc.env, 0, &e.qt)
                    .expect("printed type");
                let tv = eval(&et, &sc.env).unwrap();
                check(&sc.ctx, &sc.env, 0, &e.t, &tv)
                    .expect("sampled pair re-checks");
            }
            None => misses += 1,
        }
    }
    assert_eq!(landed, 20, "walk stalled after {misses} misses");
}

#[test]
fn backward_sampling_and_respell() {
    let p = prelude();
    let sc = root_scope(&p, &["Nat".to_string(), "add".to_string()]);
    let gv = goal_value(&sc, "(-> Nat Nat)");
    let mut g = Gen::new();
    let mut rng = Rng::new(2);
    let mut terms = Vec::new();
    for _ in 0..15 {
        let (t, _) = sample_goal(&mut g, &sc, &gv, &mut rng, 8, 6.0,
                                 20, 4000).expect("sample");
        terms.push(t);
    }
    // ascription kinds land on sampled terms
    for kind in [RwKind::TheRoot, RwKind::TheIn] {
        let hit = terms.iter().any(
            |t| respell(&sc, t, &gv, &mut rng, Some(kind), 8)
                .is_some());
        assert!(hit, "ascription rewrite never landed");
    }
    // let/beta need a *closed* non-var inferable site, which sampled
    // terms need not contain; pin them on a term that has one
    let t = lam("q", apv("add", vec![apv("add", vec![nat(2), nat(2)]),
                                     v("q")]));
    let (nt, _) = respell(&sc, &t, &gv, &mut rng, Some(RwKind::Let), 16)
        .expect("let rewrite");
    if let Term::Let(x, bv, b) = &nt {
        assert!(!matches!(**bv, Term::Var(_)));
        assert_eq!(count_uses(b, x), 1,
                   "respelled let must be single-use");
    } else {
        panic!("let rewrite made {}", to_str(&nt));
    }
    let (nb, _) = respell(&sc, &t, &gv, &mut rng, Some(RwKind::Beta),
                          16).expect("beta rewrite");
    let is_redex = matches!(&nb, Term::App(f, _)
                            if matches!(&**f, Term::The(..)));
    assert!(is_redex, "beta made {}", to_str(&nb));
}

#[test]
fn sampled_declarations_indexed() {
    let p = prelude();
    let sc = root_scope(&p, &["Nat".to_string(), "Bool".to_string(),
                              "Fin".to_string()]);
    let mut g = Gen::new();
    g.steps = i64::MAX / 2;
    let mut rng = Rng::new(3);
    let mut made = 0;
    let (mut idxed, mut res_idx, mut rec_idx) = (false, false, false);
    for _ in 0..200 {
        let (dt, _) = match sample_desc(&mut g, &sc, &mut rng) {
            Ok(x) => x,
            Err(_) => continue,
        };
        if infer(&sc.ctx, &sc.env, 0, &dt).is_err() {
            continue;
        }
        made += 1;
        if let Term::Mu(d) = &dt {
            if !d.indices.is_empty() {
                idxed = true;
            }
            for c in d.cons() {
                if !c.res.is_empty() {
                    res_idx = true;
                }
                for f in &c.fields {
                    if matches!(f, Field::Rec(_, is) if !is.is_empty()) {
                        rec_idx = true;
                    }
                }
            }
        }
    }
    assert!(made >= 100, "only {made} declarations typechecked");
    assert!(idxed && res_idx && rec_idx,
            "indexed features missing: idx={idxed} res={res_idx} \
             rec={rec_idx}");
}

#[test]
fn grammar_coverage() {
    // The mixed corpus must exercise the core constructs, and every
    // emitted record must pass the reward oracle.
    let p = prelude();
    let names = vec!["add".to_string(), "mul".to_string(),
                     "Nat".to_string(), "Bool".to_string()];
    let cfg = BatchCfg {
        goals: vec!["(-> Nat Nat)".into(), "U0".into()],
        use_names: names.clone(),
        n: 150,
        respell_p: 0.35,
        min_budget: 6,
        seed: 5,
        ..BatchCfg::default()
    };
    let mut mixer = Mixer::new(&p, cfg).unwrap();
    let mut tags = std::collections::HashSet::new();
    let mut sources = std::collections::HashSet::new();
    let mut n = 0;
    while n < 150 {
        let r = match mixer.next() {
            Some(r) => r,
            None => break,
        };
        oracle(&p, &names, &r.ty, &r.term)
            .unwrap_or_else(|e| panic!(
                "record fails oracle: {} : {} ({e})", r.term, r.ty));
        for s in [r.ty.as_str(), r.term.as_str()] {
            for (needle, tag) in [
                ("(lam ", "lam"), ("(pi ", "pi"), ("(-> ", "pi"),
                ("(let ", "let"), ("(the ", "the"),
                ("(elim ", "elim"), ("(data ", "mu"), ("U0", "u")] {
                if s.contains(needle) {
                    tags.insert(tag);
                }
            }
        }
        sources.insert(r.source);
        n += 1;
    }
    assert!(n >= 100, "only {n} records");
    for want in ["lam", "pi", "elim", "u"] {
        assert!(tags.contains(want), "missing {want}: {tags:?}");
    }
    assert!(sources.len() >= 2, "single source only: {sources:?}");
}

#[test]
fn respelled_corpus_reaches_the() {
    let p = prelude();
    let cfg = BatchCfg {
        goals: vec!["(-> Nat Nat)".into()],
        use_names: vec!["add".into(), "mul".into(), "Nat".into()],
        n: 120,
        respell_p: 1.0,
        min_budget: 6,
        seed: 11,
        forward_weight: 0.0,
        ..BatchCfg::default()
    };
    let mut mixer = Mixer::new(&p, cfg).unwrap();
    let mut saw_the = false;
    for _ in 0..120 {
        match mixer.next() {
            Some(r) => {
                if r.term.contains("(the ") {
                    saw_the = true;
                    break;
                }
            }
            None => break,
        }
    }
    assert!(saw_the, "respelled corpus never produced `the`");
}

#[test]
fn parser_round_trips() {
    let p = prelude();
    let sc = root_scope(&p, &[]);
    for src in [
        "(-> Nat Nat)",
        "(pi (a Nat) (pi (b Nat) (-> (Id Nat a b) (Id Nat b a))))",
        "(Sig Nat (lam (n) (Id Nat n 2)))",
        "U0",
        "(let (V (data VN ((n Nat)) (nil -> 0) \
         (cons (k Nat) (x Nat) (xs rec k) -> (suc k)))) (-> (V 1) \
         (V 1)))",
    ] {
        let t = parse_goal(src)
            .unwrap_or_else(|e| panic!("parse {src}: {e}"));
        infer_type(&sc.ctx, &sc.env, 0, &t)
            .unwrap_or_else(|e| panic!("typecheck {src}: {e:?}"));
    }
    // (the Nat 3) parses and infers as a *term* at Nat
    let t = parse_goal("(the Nat 3)").unwrap();
    let (tv, _) = infer(&sc.ctx, &sc.env, 0, &t).unwrap();
    let natv = eval(&v("Nat"), &sc.env).unwrap();
    assert!(conv(&tv, &natv, 0).unwrap());
}

#[test]
fn deterministic_by_seed() {
    let p = prelude();
    let mk = |seed: u64| -> Vec<String> {
        let cfg = BatchCfg { n: 30, seed, ..BatchCfg::default() };
        let mut mixer = Mixer::new(&p, cfg).unwrap();
        let mut out = Vec::new();
        for _ in 0..30 {
            match mixer.next() {
                Some(r) => out.push(r.jsonl()),
                None => break,
            }
        }
        out
    };
    assert_eq!(mk(42), mk(42), "same seed must reproduce the corpus");
    assert_ne!(mk(42), mk(43), "different seeds should differ");
}
