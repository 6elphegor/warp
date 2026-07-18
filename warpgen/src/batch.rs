//! Batch building for LLM training: interleaved backward/forward
//! streams with on-the-fly respelling, observational-key dedup, and
//! JSONL records. Also the RL-side helpers: `oracle` (is this term a
//! valid inhabitant of this parsed type?) and `entropy_reward` (the
//! type-generator reward, maximal at 50% solve rate).

use crate::backward::{sample_goal, Gen};
use crate::forward::{type_head, FTable};
use crate::kernel::*;
use crate::parse::parse_goal;
use crate::prelude::Prelude;
use crate::respell::respell;
use crate::rng::Rng;
use crate::scope::{register_local_data, root_scope, Scope};
use std::collections::HashSet;

pub struct Record {
    pub ty: String,
    pub term: String,
    pub dl: usize,
    pub source: &'static str,
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 =>
                out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

impl Record {
    pub fn jsonl(&self) -> String {
        format!("{{\"type\": \"{}\", \"term\": \"{}\", \"dl\": {}, \
                 \"source\": \"{}\"}}",
                esc(&self.ty), esc(&self.term), self.dl, self.source)
    }
}

pub struct BatchCfg {
    pub goals: Vec<String>,
    pub use_names: Vec<String>,
    pub n: usize,
    pub backward_weight: f64,
    pub forward_weight: f64,
    pub respell_p: f64,
    pub forward_max_dl: usize,
    pub forward_depth: usize,
    pub min_budget: usize,
    pub tau: f64,
    pub max_budget: usize,
    pub theorems_only: bool,
    pub seed: u64,
}

impl Default for BatchCfg {
    fn default() -> BatchCfg {
        BatchCfg {
            goals: vec!["(-> Nat Nat)".into()],
            use_names: vec!["add".into(), "mul".into(), "Nat".into(),
                            "Bool".into()],
            n: 100,
            backward_weight: 0.6,
            forward_weight: 0.4,
            respell_p: 0.15,
            forward_max_dl: 14,
            forward_depth: 2,
            min_budget: 3,
            tau: 10.0,
            max_budget: 40,
            theorems_only: false,
            seed: 0,
        }
    }
}

struct BackSrc {
    sc: Scope,
    goal: Value,
    goal_str: String,
}

/// The mixed generator: each call to `next` draws a source by weight
/// and produces one checked (type, term) pair. Backward pairs carry
/// the goal as the type; forward pairs carry the type read off the
/// construction (hindsight relabeling). Dedup is by (type, term) text
/// over the union of streams.
pub struct Mixer {
    gen: Gen,
    rng: Rng,
    backs: Vec<BackSrc>,
    fwd: FTable,
    fwd_sc: Scope,
    cfg: BatchCfg,
    seen: HashSet<(String, String)>,
    pub misses: usize,
}

impl Mixer {
    pub fn new(p: &Prelude, cfg: BatchCfg) -> Result<Mixer, String> {
        let mut gen = Gen::new();
        gen.steps = i64::MAX / 2;
        let mut backs = Vec::new();
        for gsrc in &cfg.goals {
            let mut sc = root_scope(p, &cfg.use_names);
            let gt = parse_goal(gsrc)?;
            let (_, eg) = infer_type(&sc.ctx, &sc.env, 0, &gt)
                .map_err(|e| format!("goal {gsrc:?}: {e:?}"))?;
            register_local_data(&eg, &mut sc, None);
            let gv = eval(&eg, &sc.env)
                .map_err(|e| format!("goal {gsrc:?}: {e:?}"))?;
            let gq = quote(&gv, 0, None)
                .map_err(|e| format!("goal {gsrc:?}: {e:?}"))?;
            backs.push(BackSrc { sc, goal: gv, goal_str: to_str(&gq) });
        }
        let fwd_sc = root_scope(p, &cfg.use_names);
        let fwd = FTable::new(fwd_sc.clone(), cfg.forward_max_dl,
                              cfg.forward_depth);
        let rng = Rng::new(cfg.seed);
        Ok(Mixer { gen, rng, backs, fwd, fwd_sc, cfg,
                   seen: HashSet::new(), misses: 0 })
    }

    pub fn next(&mut self) -> Option<Record> {
        for _ in 0..200 {
            let total = self.cfg.backward_weight
                + self.cfg.forward_weight;
            let go_back = !self.backs.is_empty()
                && self.rng.random() * total < self.cfg.backward_weight;
            let (rec, sc) = if go_back {
                let i = self.rng.randrange(self.backs.len());
                (self.next_backward(i), self.backs[i].sc.clone())
            } else {
                (self.next_forward(), self.fwd_sc.clone())
            };
            match rec {
                Some(r) => {
                    // Only emit records that round-trip: the printed
                    // pair must re-parse and re-check, so every
                    // record is oracle-verifiable by construction.
                    if !roundtrips(&sc, &r) {
                        self.misses += 1;
                        continue;
                    }
                    let key = (r.ty.clone(), r.term.clone());
                    if self.seen.insert(key) {
                        return Some(r);
                    }
                    self.misses += 1;
                }
                None => self.misses += 1,
            }
        }
        None
    }

    fn next_backward(&mut self, i: usize) -> Option<Record> {
        let (goal, goal_str, sc) = {
            let b = &self.backs[i];
            (b.goal.clone(), b.goal_str.clone(), b.sc.clone())
        };
        let (mut t, _et) = sample_goal(
            &mut self.gen, &sc, &goal, &mut self.rng,
            self.cfg.min_budget, self.cfg.tau, self.cfg.max_budget,
            200)?;
        let mut source: &'static str = "backward";
        if self.cfg.respell_p > 0.0
            && self.rng.random() < self.cfg.respell_p {
            if let Some((nt, _)) = respell(&sc, &t, &goal,
                                           &mut self.rng, None, 8) {
                t = nt;
                source = "backward+respell";
            }
        }
        let dl = 1 + count_nodes(&t);
        Some(Record { ty: goal_str, term: to_str(&t), dl, source })
    }

    fn next_forward(&mut self) -> Option<Record> {
        for _ in 0..400 {
            if let Some(i) = self.fwd.random_step(&mut self.rng) {
                let (mut t, qt, tv, dl) = {
                    let e = &self.fwd.entries[i];
                    (e.t.clone(), e.qt.clone(), e.tv.clone(), e.dl)
                };
                if self.cfg.theorems_only
                    && type_head(&qt) != Some("Id") {
                    continue;
                }
                let mut source: &'static str = "forward";
                if self.cfg.respell_p > 0.0
                    && self.rng.random() < self.cfg.respell_p {
                    if let Some((nt, _)) = respell(
                        &self.fwd_sc, &t, &tv, &mut self.rng, None, 8) {
                        t = nt;
                        source = "forward+respell";
                    }
                }
                let dl = if source == "forward" { dl }
                         else { 1 + count_nodes(&qt) + count_nodes(&t) };
                return Some(Record { ty: to_str(&qt),
                                     term: to_str(&t), dl, source });
            }
        }
        None
    }
}

fn roundtrips(sc: &Scope, r: &Record) -> bool {
    let ty = match parse_goal(&r.ty) {
        Ok(t) => t,
        Err(_) => return false,
    };
    let eg = match infer_type(&sc.ctx, &sc.env, 0, &ty) {
        Ok((_, eg)) => eg,
        Err(_) => return false,
    };
    let gv = match eval(&eg, &sc.env) {
        Ok(v) => v,
        Err(_) => return false,
    };
    let tm = match parse_goal(&r.term) {
        Ok(t) => t,
        Err(_) => return false,
    };
    check(&sc.ctx, &sc.env, 0, &tm, &gv).is_ok()
}

// ---------------------------------------------------------------------------
// RL-side helpers.
// ---------------------------------------------------------------------------

/// The reward oracle: parse a model-produced type and a model-produced
/// term, check the term at the type. Ok(()) is "valid inhabitant".
/// The printed syntax round-trips completely -- elim's motive-target
/// universe is derived by the kernel, never spelled -- so no retries.
pub fn oracle(p: &Prelude, use_names: &[String], type_src: &str,
              term_src: &str) -> Result<(), String> {
    set_fuel(50_000_000);
    let mut sc = root_scope(p, use_names);
    let gt = parse_goal(type_src)?;
    let (_, eg) = infer_type(&sc.ctx, &sc.env, 0, &gt)
        .map_err(|e| format!("type does not typecheck: {e:?}"))?;
    register_local_data(&eg, &mut sc, None);
    let gv = eval(&eg, &sc.env).map_err(|e| format!("{e:?}"))?;
    let tm = parse_goal(term_src)?;
    check(&sc.ctx, &sc.env, 0, &tm, &gv)
        .map(|_| ())
        .map_err(|e| format!("term does not check: {e:?}"))
}

/// Type-generator reward: binary-entropy of the solver's success rate
/// on the generated type. Maximal (1.0) at rate 0.5; zero at 0 and 1 --
/// a type the solver always solves or never solves teaches nothing.
pub fn entropy_reward(successes: usize, attempts: usize) -> f64 {
    if attempts == 0 {
        return 0.0;
    }
    let q = successes as f64 / attempts as f64;
    if q <= 0.0 || q >= 1.0 {
        return 0.0;
    }
    -(q * q.log2() + (1.0 - q) * (1.0 - q).log2())
}
