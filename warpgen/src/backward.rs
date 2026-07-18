//! Backward (goal-directed) enumeration and sampling, ported from
//! generate.py: any type is a goal; productions are variables,
//! constructors (generate-and-check at indexed goals), application
//! spines, eliminations with synthesized and enumerated motives,
//! maximal-sharing lets, and -- at universe goals -- pis and fresh
//! data declarations whose parts are themselves sampled.

use crate::kernel::*;
use crate::rng::{weighted, Rng};
use crate::scope::Scope;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Debug)]
pub enum GErr {
    Fail,
    Exhausted,
    K(Err),
}

impl From<Err> for GErr {
    fn from(e: Err) -> GErr {
        GErr::K(e)
    }
}

pub type S<T> = Result<T, GErr>;

fn fail<T>() -> S<T> {
    Err(GErr::Fail)
}

pub struct Gen {
    pub enum_cache: HashMap<(String, usize, String), Rc<Vec<Term>>>,
    pub desc_n: usize,
    pub steps: i64,
}

impl Gen {
    pub fn new() -> Gen {
        Gen { enum_cache: HashMap::new(), desc_n: 0,
              steps: 1_000_000_000 }
    }
}

pub fn safe_conv(a: &Value, b: &Value, l: usize) -> bool {
    conv(a, b, l).unwrap_or(false)
}

pub fn eval_arg(sc: &Scope, a: &Term, tv: &Value) -> R<Value> {
    let ea = check(&sc.ctx, &sc.env, sc.l(), a, tv)?;
    eval(&ea, &sc.env)
}

pub fn is_data(tv: &Value) -> bool {
    matches!(tv, Value::VMu(d, _, idx) if idx.len() == d.indices.len())
}

pub fn goal_level(sc: &Scope, goal: &Value) -> u32 {
    let q = match quote(goal, sc.l(), Some(&sc.names)) {
        Ok(q) => q,
        Err(_) => return 0,
    };
    infer_type(&sc.ctx, &sc.env, sc.l(), &q).map(|(l, _)| l).unwrap_or(0)
}

fn teq(a: &Term, b: &Term) -> bool {
    to_str(a) == to_str(b)
}

// ---------------------------------------------------------------------------
// Motive synthesis: goal abstraction over index/scrutinee occurrences.
// ---------------------------------------------------------------------------

pub fn replace_sub(t: &Term, pairs: &[(Term, String)]) -> Term {
    for (s, nm) in pairs {
        if teq(t, s) {
            return var(nm);
        }
    }
    match t {
        Term::Var(_) | Term::U(_) | Term::Mu(_) => t.clone(),
        Term::Pi(x, a, b) => Term::Pi(
            x.clone(), Rc::new(replace_sub(a, pairs)),
            Rc::new(replace_sub(b, pairs))),
        Term::Lam(x, b) =>
            Term::Lam(x.clone(), Rc::new(replace_sub(b, pairs))),
        Term::App(a, b) => Term::App(
            Rc::new(replace_sub(a, pairs)),
            Rc::new(replace_sub(b, pairs))),
        Term::Let(x, a, b) => Term::Let(
            x.clone(), Rc::new(replace_sub(a, pairs)),
            Rc::new(replace_sub(b, pairs))),
        Term::The(a, b) => Term::The(
            Rc::new(replace_sub(a, pairs)),
            Rc::new(replace_sub(b, pairs))),
        Term::Con(tag, args) => Term::Con(
            tag.clone(),
            Rc::new(args.iter().map(|a| replace_sub(a, pairs)).collect())),
        Term::ConStar(tag, args, kinds) => Term::ConStar(
            tag.clone(),
            Rc::new(args.iter().map(|a| replace_sub(a, pairs)).collect()),
            kinds.clone()),
        Term::Elim(s, m, cs) => Term::Elim(
            Rc::new(replace_sub(s, pairs)),
            Rc::new(replace_sub(m, pairs)),
            Rc::new(cs.iter()
                    .map(|(k, c)| (k.clone(), replace_sub(c, pairs)))
                    .collect())),
    }
}

pub fn count_uses(t: &Term, x: &str) -> usize {
    match t {
        Term::Var(y) => usize::from(y == x),
        Term::U(_) => 0,
        Term::Pi(b, a, c) | Term::Let(b, a, c) =>
            count_uses(a, x)
            + if b == x { 0 } else { count_uses(c, x) },
        Term::Lam(b, c) =>
            if b == x { 0 } else { count_uses(c, x) },
        Term::App(a, b) | Term::The(a, b) =>
            count_uses(a, x) + count_uses(b, x),
        Term::Con(_, args) | Term::ConStar(_, args, _) =>
            args.iter().map(|a| count_uses(a, x)).sum(),
        Term::Elim(s, m, cs) =>
            count_uses(s, x) + count_uses(m, x)
            + cs.iter().map(|(_, c)| count_uses(c, x)).sum::<usize>(),
        Term::Mu(d) => {
            let mut n = 0;
            let mut bound = false;
            for (nm, ty) in &d.indices {
                if !bound {
                    n += count_uses(ty, x);
                }
                bound = bound || nm == x;
            }
            for con in d.cons.borrow().iter() {
                let mut b = false;
                for f in &con.fields {
                    if !b {
                        n += match f {
                            Field::Arg(_, ty) => count_uses(ty, x),
                            Field::Rec(_, idxs) => idxs.iter()
                                .map(|i| count_uses(i, x)).sum(),
                        };
                    }
                    b = b || f.name() == x;
                }
                if !b {
                    n += con.res.iter()
                        .map(|r| count_uses(r, x)).sum::<usize>();
                }
            }
            n
        }
    }
}

pub fn abstraction_motives(sc: &Scope, goal: &Value, scrut_nm: &str,
                           idxvals: &[Value]) -> Vec<Term> {
    let l = sc.l();
    let gq = match quote(goal, l, Some(&sc.names)) {
        Ok(q) => q,
        Err(_) => return vec![],
    };
    let mut slots: Vec<(Term, String)> = Vec::new();
    for (j, iv) in idxvals.iter().enumerate() {
        if let Ok(q) = quote(iv, l, Some(&sc.names)) {
            slots.push((q, format!("i{l}.{j}")));
        } else {
            return vec![];
        }
    }
    slots.push((var(scrut_nm), format!("x{l}.s")));
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for mask in 0..(1usize << slots.len()) {
        let mut pairs: Vec<(Term, String)> = (0..slots.len())
            .filter(|j| mask >> j & 1 == 1)
            .map(|j| slots[j].clone())
            .collect();
        pairs.sort_by_key(|p| std::cmp::Reverse(count_nodes(&p.0)));
        let mut mt = if pairs.is_empty() { gq.clone() }
                     else { replace_sub(&gq, &pairs) };
        for j in (0..slots.len()).rev() {
            mt = Term::Lam(slots[j].1.clone(), Rc::new(mt));
        }
        let key = to_str(&mt);
        if seen.insert(key) {
            out.push(mt);
        }
    }
    out
}

pub fn try_motive(sc: &Scope, mt: &Term, mty: &Value, idx: &[Value],
                  scrutv: &Value, goal: &Value) -> Option<Value> {
    let emt = check(&sc.ctx, &sc.env, sc.l(), mt, mty).ok()?;
    let pv = eval(&emt, &sc.env).ok()?;
    let mut args: Vec<Value> = idx.to_vec();
    args.push(scrutv.clone());
    let applied = vapps(pv.clone(), args).ok()?;
    if safe_conv(&applied, goal, sc.l()) {
        Some(pv)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Enumeration in description-length order (memoized size slices).
// ---------------------------------------------------------------------------

pub fn enum_at(g: &mut Gen, sc: &Scope, goal: &Value, size: usize)
               -> Rc<Vec<Term>> {
    let key = quote(goal, sc.l(), Some(&sc.names))
        .map(|q| (to_str(&q), size, sc.sig())).ok();
    if let Some(k) = &key {
        if let Some(v) = g.enum_cache.get(k) {
            return v.clone();
        }
    }
    let mut out = Vec::new();
    enum_at_into(g, sc, goal, size, &mut out);
    let out = Rc::new(out);
    if let Some(k) = key {
        g.enum_cache.insert(k, out.clone());
    }
    out
}

fn enum_at_into(g: &mut Gen, sc: &Scope, goal: &Value, size: usize,
                out: &mut Vec<Term>) {
    if size < 1 {
        return;
    }
    let l = sc.l();
    if size == 1 {
        for (nm, tv) in &sc.vars {
            if safe_conv(tv, goal, l) {
                out.push(var(nm));
            }
        }
        if let Value::VU(u) = goal {
            if *u >= 1 {
                out.push(Term::U(u - 1));
            }
        }
    }
    if let Value::VPi(gx, dom, clo) = goal {
        let x = format!("x{l}");
        let (sc2, xv) = sc.bind(&x, (**dom).clone());
        if let Ok(bgoal) = capply(gx, clo, xv) {
            for b in enum_at(g, &sc2, &bgoal, size - 1).iter() {
                out.push(Term::Lam(x.clone(), Rc::new(b.clone())));
            }
        }
    }
    if is_data(goal) {
        enum_cons(g, sc, goal, size, out);
    }
    if matches!(goal, Value::VU(_)) && size >= 3 {
        for ds in 1..(size - 1) {
            let doms = enum_at(g, sc, goal, ds);
            for da in doms.iter() {
                let av = match eval_arg(sc, da, goal) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let x = format!("x{l}");
                let (sc2, _) = sc.bind(&x, av);
                for db in enum_at(g, &sc2, goal, size - 1 - ds).iter() {
                    out.push(Term::Pi(x.clone(), Rc::new(da.clone()),
                                      Rc::new(db.clone())));
                }
            }
        }
    }
    enum_spines(g, sc, goal, size, out);
    enum_elims(g, sc, goal, size, out);
    enum_lets(g, sc, goal, size, out);
}

fn enum_cons(g: &mut Gen, sc: &Scope, goal: &Value, size: usize,
             out: &mut Vec<Term>) {
    let (d, denv, idx) = match mu_parts(goal) {
        Ok(p) => p,
        Err(_) => return,
    };
    let selfb = Value::VMu(d.clone(), denv.clone(), Rc::new(vec![]));
    for con in d.cons() {
        if !con.fields.is_empty() && 1 + con.fields.len() > size {
            continue;
        }
        if con.fields.is_empty() {
            if size == 1 {
                cons_leaf(sc, &con, &denv.clone(), &idx, &[], out);
            }
            continue;
        }
        cons_go(g, sc, &con, &selfb, &denv, &idx, 0,
                denv.clone(), Vec::new(), size - 1, out);
    }
}

fn cons_leaf(sc: &Scope, con: &ConDecl, fe: &Env, idx: &[Value],
             args: &[Term], out: &mut Vec<Term>) {
    for (gv, r) in idx.iter().zip(con.res.iter()) {
        match eval(r, fe) {
            Ok(rv) if safe_conv(&rv, gv, sc.l()) => {}
            _ => return,
        }
    }
    out.push(Term::Con(con.tag.clone(), Rc::new(args.to_vec())));
}

#[allow(clippy::too_many_arguments)]
fn cons_go(g: &mut Gen, sc: &Scope, con: &ConDecl, selfb: &Value,
           denv: &Env, idx: &[Value], i: usize, fe: Env,
           args: Vec<Term>, rem: usize, out: &mut Vec<Term>) {
    if i == con.fields.len() {
        if rem == 0 {
            cons_leaf(sc, con, &fe, idx, &args, out);
        }
        return;
    }
    let f = &con.fields[i];
    let tv = match f {
        Field::Arg(_, ft) => match eval(ft, &fe) {
            Ok(v) => v,
            Err(_) => return,
        },
        Field::Rec(_, idxs) => {
            let mut ivs = Vec::new();
            for t in idxs {
                match eval(t, &fe) {
                    Ok(v) => ivs.push(v),
                    Err(_) => return,
                }
            }
            match vapps(selfb.clone(), ivs) {
                Ok(v) => v,
                Err(_) => return,
            }
        }
    };
    let hi = rem.saturating_sub(con.fields.len() - i - 1);
    for si in 1..=hi {
        for a in enum_at(g, sc, &tv, si).iter() {
            let av = match eval_arg(sc, a, &tv) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let mut nargs = args.clone();
            nargs.push(a.clone());
            cons_go(g, sc, con, selfb, denv, idx, i + 1,
                    ext(&fe, f.name(), av), nargs, rem - si, out);
        }
    }
}

pub fn head_compatible(headty: &Value, goal: &Value, l: usize) -> bool {
    if matches!(goal, Value::VPi(..)) {
        return true; // partial applications may stop at any Pi
    }
    let mut tv = headty.clone();
    let mut k = l + 4096;
    loop {
        match &tv {
            Value::VPi(x, _, clo) => {
                match capply(x, clo, vvar(k)) {
                    Ok(nv) => tv = nv,
                    Err(_) => return true,
                }
                k += 1;
            }
            _ => break,
        }
    }
    match (&tv, goal) {
        (Value::VMu(a, _, _), Value::VMu(b, _, _)) => Rc::ptr_eq(a, b),
        (Value::VMu(..), Value::VU(_)) => false,
        (Value::VU(_), Value::VMu(..)) => false,
        _ => true,
    }
}

fn enum_spines(g: &mut Gen, sc: &Scope, goal: &Value, size: usize,
               out: &mut Vec<Term>) {
    for (nm, tv) in sc.vars.clone() {
        if matches!(tv, Value::VPi(..))
            && head_compatible(&tv, goal, sc.l()) {
            spine(g, sc, var(&nm), &tv, 1, goal, size, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spine(g: &mut Gen, sc: &Scope, t: Term, tv: &Value, used: usize,
         goal: &Value, size: usize, out: &mut Vec<Term>) {
    if matches!(t, Term::App(..)) && used == size
        && safe_conv(tv, goal, sc.l()) {
        out.push(t.clone());
    }
    let (x, dom, clo) = match tv {
        Value::VPi(x, dom, clo) => (x, dom, clo),
        _ => return,
    };
    for asize in 1..size.saturating_sub(used) {
        for a in enum_at(g, sc, dom, asize).iter() {
            let av = match eval_arg(sc, a, dom) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let ntv = match capply(x, clo, av) {
                Ok(v) => v,
                Err(_) => continue,
            };
            spine(g, sc,
                  Term::App(Rc::new(t.clone()), Rc::new(a.clone())),
                  &ntv, used + 1 + asize, goal, size, out);
        }
    }
}

fn enum_elims(g: &mut Gen, sc: &Scope, goal: &Value, size: usize,
              out: &mut Vec<Term>) {
    for (nm, tv) in sc.vars.clone() {
        if !is_data(&tv) {
            continue;
        }
        let (d, denv, idx) = match mu_parts(&tv) {
            Ok(p) => p,
            Err(_) => continue,
        };
        let ncons = d.ncons();
        if size < 3 + ncons {
            continue;
        }
        let glev = goal_level(sc, goal);
        let mty = match motive_ty(&d, &denv, &denv, 0,
                                  &Rc::new(vec![]), glev) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let scrutv = match sc.env.get(&nm) {
            Some(v) => v.clone(),
            None => continue,
        };
        let mut cands: Vec<(usize, Term)> =
            abstraction_motives(sc, goal, &nm, &idx)
            .into_iter().map(|mt| (1, mt)).collect();
        for msz in 1..=(size.saturating_sub(2 + ncons)) {
            for mt in enum_at(g, sc, &mty, msz).iter() {
                cands.push((msz, mt.clone()));
            }
        }
        let mut seen = std::collections::HashSet::new();
        for (charge, mt) in cands {
            let key = to_str(&mt);
            if !seen.insert(key)
                || size.saturating_sub(2 + charge) < ncons {
                continue;
            }
            let pv = match try_motive(sc, &mt, &mty, &idx, &scrutv,
                                      goal) {
                Some(pv) => pv,
                None => continue,
            };
            let mut ctypes = Vec::new();
            let mut ok = true;
            for con in d.cons() {
                match case_type(&denv, &d, &pv, &con) {
                    Ok(ct) => ctypes.push((con.tag.clone(), ct)),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut acc = Vec::new();
            gocases(g, sc, &ctypes, 0, size - 2 - charge, &mut acc,
                    &mut |cases| {
                        out.push(Term::Elim(
                            Rc::new(var(&nm)),
                            Rc::new(mt.clone()), Rc::new(cases)));
                    });
        }
    }
}

fn gocases(g: &mut Gen, sc: &Scope, ctypes: &[(String, Value)],
           i: usize, rem: usize, acc: &mut Vec<(String, Term)>,
           emit: &mut impl FnMut(Vec<(String, Term)>)) {
    if i == ctypes.len() {
        if rem == 0 {
            emit(acc.clone());
        }
        return;
    }
    let (tag, ct) = &ctypes[i];
    let hi = rem.saturating_sub(ctypes.len() - i - 1);
    for si in 1..=hi {
        for c in enum_at(g, sc, ct, si).iter() {
            acc.push((tag.clone(), c.clone()));
            gocases(g, sc, ctypes, i + 1, rem - si, acc, emit);
            acc.pop();
        }
    }
}

fn enum_neutrals(g: &mut Gen, sc: &Scope, size: usize)
                 -> Vec<(Term, Value)> {
    let mut out = Vec::new();
    for (nm, tv) in sc.vars.clone() {
        if matches!(tv, Value::VPi(..)) {
            neutral_spine(g, sc, var(&nm), &tv, 1, size, &mut out);
        }
    }
    out
}

fn neutral_spine(g: &mut Gen, sc: &Scope, t: Term, tv: &Value,
                 used: usize, size: usize,
                 out: &mut Vec<(Term, Value)>) {
    if used == size && matches!(t, Term::App(..)) {
        out.push((t.clone(), tv.clone()));
    }
    let (x, dom, clo) = match tv {
        Value::VPi(x, dom, clo) => (x, dom, clo),
        _ => return,
    };
    for asize in 1..size.saturating_sub(used) {
        for a in enum_at(g, sc, dom, asize).iter() {
            let av = match eval_arg(sc, a, dom) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let ntv = match capply(x, clo, av) {
                Ok(v) => v,
                Err(_) => continue,
            };
            neutral_spine(g, sc,
                          Term::App(Rc::new(t.clone()),
                                    Rc::new(a.clone())),
                          &ntv, used + 1 + asize, size, out);
        }
    }
}

fn enum_lets(g: &mut Gen, sc: &Scope, goal: &Value, size: usize,
             out: &mut Vec<Term>) {
    if size < 7 {
        return;
    }
    let x = format!("k{}.{}", sc.l(), sc.defs.len());
    for vs in 3..(size - 3) {
        for (vt, vty) in enum_neutrals(g, sc, vs) {
            let vv = match eval_arg(sc, &vt, &vty) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let sc2 = sc.bind_def(&x, vty.clone(), vv);
            for b in enum_at(g, &sc2, goal, size - 1 - vs).iter() {
                if count_uses(b, &x) >= 2 {
                    out.push(Term::Let(x.clone(), Rc::new(vt.clone()),
                                       Rc::new(b.clone())));
                }
            }
        }
    }
}

/// First `want` inhabitants in DL order; emit returns false to stop.
pub fn enumerate_goal(g: &mut Gen, sc: &Scope, goal: &Value,
                      want: usize, max_size: usize,
                      emit: &mut impl FnMut(&Term, &Term, usize) -> bool) {
    let mut seen = std::collections::HashSet::new();
    let mut found = 0;
    for size in 1..=max_size {
        for t in enum_at(g, sc, goal, size).iter() {
            let key = to_str(t);
            if !seen.insert(key) {
                continue;
            }
            let et = match check(&sc.ctx, &sc.env, sc.l(), t, goal) {
                Ok(et) => et,
                Err(_) => continue,
            };
            if !emit(t, &et, size) {
                return;
            }
            found += 1;
            if found >= want {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sampling: weighted random descent under a geometric DL prior.
// ---------------------------------------------------------------------------

pub fn sample_desc(g: &mut Gen, sc: &Scope, rng: &mut Rng)
                   -> S<(Term, Vec<Value>)> {
    g.desc_n += 1;
    let name = format!("T{}", g.desc_n);
    let mut indices = Vec::new();
    let mut ivs = Vec::new();
    if rng.random() < 0.4 {
        let it = sample_at(g, sc, &Value::VU(0), 2, rng, 0)?;
        ivs.push(eval_arg(sc, &it, &Value::VU(0))
                 .map_err(GErr::K)?);
        indices.push(("i0".to_string(), it));
    }
    let mut cons = Vec::new();
    let ncons = 1 + usize::from(rng.random() < 0.75)
        + usize::from(rng.random() < 0.3);
    for ci in 0..ncons {
        let mut fsc = sc.clone();
        let mut fields = Vec::new();
        let nf = *rng.choice(&[0usize, 0, 1, 1, 2]);
        for fi in 0..nf {
            if ci > 0 && rng.random() < 0.45 {
                let mut idxs = Vec::new();
                for iv in &ivs {
                    idxs.push(sample_at(g, &fsc, iv, 2, rng, 0)?);
                }
                fields.push(Field::Rec(format!("r{fi}"), idxs));
            } else {
                let t = sample_at(g, &fsc, &Value::VU(0), 3, rng, 0)?;
                let tv = eval_arg(&fsc, &t, &Value::VU(0))
                    .map_err(GErr::K)?;
                fields.push(Field::Arg(format!("a{fi}"), t));
                let (nsc, _) = fsc.bind(&format!("a{fi}"), tv);
                fsc = nsc;
            }
        }
        let mut res = Vec::new();
        for iv in &ivs {
            res.push(sample_at(g, &fsc, iv, 3, rng, 0)?);
        }
        cons.push(ConDecl { tag: format!("c{ci}"), fields, res });
    }
    Ok((Term::Mu(Desc::new(name, indices, cons)), ivs))
}

pub fn sample_at(g: &mut Gen, sc: &Scope, goal: &Value, budget: usize,
                 rng: &mut Rng, depth: usize) -> S<Term> {
    g.steps -= 1;
    if g.steps < 0 {
        return Err(GErr::Exhausted);
    }
    if depth > 40 {
        return fail();
    }
    let l = sc.l();
    if let Value::VPi(gx, dom, clo) = goal {
        let x = format!("x{l}");
        let (sc2, xv) = sc.bind(&x, (**dom).clone());
        let bgoal = capply(gx, clo, xv).map_err(GErr::K)?;
        let b = sample_at(g, &sc2, &bgoal, budget.saturating_sub(1),
                          rng, depth + 1)?;
        return Ok(Term::Lam(x, Rc::new(b)));
    }
    let match_vars: Vec<String> = sc.vars.iter()
        .filter(|(_, tv)| safe_conv(tv, goal, l))
        .map(|(nm, _)| nm.clone())
        .collect();
    let mut opts: Vec<(&str, f64)> = Vec::new();
    if !match_vars.is_empty() {
        opts.push(("var", 1.6));
    }
    if is_data(goal) {
        opts.push(("con", 1.5));
    }
    if budget >= 4 && sc.vars.iter().any(|(_, tv)| is_data(tv)) {
        opts.push(("elim", 1.0));
    }
    if let Value::VU(u) = goal {
        if *u >= 1 {
            opts.push(("u", 0.2));
        }
        if budget >= 3 {
            opts.push(("pi", 0.7));
        }
        if *u == 0 && budget >= 4 {
            opts.push(("data", 0.9));
        }
    }
    let has_pi = sc.vars.iter()
        .any(|(_, tv)| matches!(tv, Value::VPi(..)));
    if budget >= 3 && has_pi {
        opts.push(("spine", 1.2));
    }
    if budget >= 7 && has_pi {
        opts.push(("let", 0.5));
    }
    if opts.is_empty() {
        return fail();
    }
    for _ in 0..8 {
        let kind = *weighted(rng, &opts);
        match sample_kind(g, sc, goal, budget, rng, depth, kind,
                          &match_vars) {
            Ok(t) => return Ok(t),
            Err(GErr::Exhausted) => return Err(GErr::Exhausted),
            Err(_) => continue,
        }
    }
    fail()
}

#[allow(clippy::too_many_arguments)]
fn sample_kind(g: &mut Gen, sc: &Scope, goal: &Value, budget: usize,
               rng: &mut Rng, depth: usize, kind: &str,
               match_vars: &[String]) -> S<Term> {
    let l = sc.l();
    match kind {
        "var" => {
            if match_vars.is_empty() {
                return fail();
            }
            Ok(var(&match_vars[rng.randrange(match_vars.len())]
                   .clone()))
        }
        "u" => match goal {
            Value::VU(u) if *u >= 1 => Ok(Term::U(u - 1)),
            _ => fail(),
        },
        "pi" => {
            let da = sample_at(g, sc, goal, (budget / 3).max(1), rng,
                               depth + 1)?;
            let av = eval_arg(sc, &da, goal).map_err(GErr::K)?;
            let x = format!("x{l}");
            let (sc2, _) = sc.bind(&x, av);
            let db = sample_at(g, &sc2, goal,
                               budget.saturating_sub(1 + count_nodes(&da))
                               .max(1),
                               rng, depth + 1)?;
            Ok(Term::Pi(x, Rc::new(da), Rc::new(db)))
        }
        "data" => {
            let (mut t, ivs) = sample_desc(g, sc, rng)?;
            for iv in &ivs {
                let a = sample_at(g, sc, iv, 3, rng, depth + 1)?;
                t = Term::App(Rc::new(t), Rc::new(a));
            }
            check(&sc.ctx, &sc.env, l, &t, goal).map_err(GErr::K)?;
            Ok(t)
        }
        "con" => {
            let (d, denv, idx) = mu_parts(goal).map_err(GErr::K)?;
            let cons = d.cons();
            if cons.is_empty() {
                return fail();
            }
            let selfb = Value::VMu(d.clone(), denv.clone(),
                                   Rc::new(vec![]));
            let ws: Vec<(usize, f64)> = cons.iter().enumerate()
                .map(|(i, c)| {
                    let has_rec = c.fields.iter()
                        .any(|f| f.kind() == Kind::Rec);
                    (i, if has_rec && budget < 3 { 0.4 } else { 1.0 })
                })
                .collect();
            let ci = *weighted(rng, &ws);
            let con = &cons[ci];
            let mut fe = denv.clone();
            let mut args = Vec::new();
            let share = ((budget.saturating_sub(1))
                         / con.fields.len().max(1)).max(1);
            for f in &con.fields {
                let tv = match f {
                    Field::Arg(_, ft) =>
                        eval(ft, &fe).map_err(GErr::K)?,
                    Field::Rec(_, idxs) => {
                        let mut ivs = Vec::new();
                        for t in idxs {
                            ivs.push(eval(t, &fe).map_err(GErr::K)?);
                        }
                        vapps(selfb.clone(), ivs).map_err(GErr::K)?
                    }
                };
                let a = sample_at(g, sc, &tv, share, rng, depth + 1)?;
                fe = ext(&fe, f.name(),
                         eval_arg(sc, &a, &tv).map_err(GErr::K)?);
                args.push(a);
            }
            for (gv, r) in idx.iter().zip(con.res.iter()) {
                if !safe_conv(&eval(r, &fe).map_err(GErr::K)?, gv, l) {
                    return fail();
                }
            }
            Ok(Term::Con(con.tag.clone(), Rc::new(args)))
        }
        "spine" | "let" => {
            let heads: Vec<(String, Value)> = sc.vars.iter()
                .filter(|(_, tv)| matches!(tv, Value::VPi(..)))
                .filter(|(_, tv)| kind == "let"
                        || head_compatible(tv, goal, l))
                .cloned()
                .collect();
            if heads.is_empty() {
                return fail();
            }
            let (nm, mut tv) = heads[rng.randrange(heads.len())].clone();
            let mut t = var(&nm);
            let mut used = 1usize;
            let div = if kind == "let" { 3 } else { 2 };
            while let Value::VPi(x, dom, clo) = &tv {
                let a = sample_at(g, sc, dom,
                                  (budget.saturating_sub(used) / div)
                                  .max(1),
                                  rng, depth + 1)?;
                let av = eval_arg(sc, &a, dom).map_err(GErr::K)?;
                used += 1 + count_nodes(&a);
                t = Term::App(Rc::new(t), Rc::new(a));
                tv = capply(x, clo, av).map_err(GErr::K)?;
            }
            if kind == "spine" {
                if !safe_conv(&tv, goal, l) {
                    return fail();
                }
                return Ok(t);
            }
            let x = format!("k{}.{}", l, sc.defs.len());
            let vv = eval_arg(sc, &t, &tv).map_err(GErr::K)?;
            let sc2 = sc.bind_def(&x, tv, vv);
            let b = sample_at(g, &sc2, goal,
                              budget.saturating_sub(1 + used).max(1),
                              rng, depth + 1)?;
            if count_uses(&b, &x) < 2 {
                return fail(); // inlining is never worse
            }
            Ok(Term::Let(x, Rc::new(t), Rc::new(b)))
        }
        "elim" => {
            let scruts: Vec<(String, Value)> = sc.vars.iter()
                .filter(|(_, tv)| is_data(tv)).cloned().collect();
            if scruts.is_empty() {
                return fail();
            }
            let (nm, tv) = scruts[rng.randrange(scruts.len())].clone();
            let (d, denv, idx) = mu_parts(&tv).map_err(GErr::K)?;
            let glev = goal_level(sc, goal);
            let mty = motive_ty(&d, &denv, &denv, 0, &Rc::new(vec![]),
                                glev).map_err(GErr::K)?;
            let mts = abstraction_motives(sc, goal, &nm, &idx);
            if mts.is_empty() {
                return fail();
            }
            let scrutv = sc.env.get(&nm).cloned()
                .ok_or(GErr::Fail)?;
            let ws: Vec<(usize, f64)> = mts.iter().enumerate()
                .map(|(i, _)| (i, if i == mts.len() - 1 { 0.5 }
                               else if i == 0 { 0.4 } else { 0.25 }))
                .collect();
            let mut found: Option<(Value, Term)> = None;
            for _ in 0..4 {
                let i = *weighted(rng, &ws);
                if let Some(pv) = try_motive(sc, &mts[i], &mty, &idx,
                                             &scrutv, goal) {
                    found = Some((pv, mts[i].clone()));
                    break;
                }
            }
            let (pv, mt) = found.ok_or(GErr::Fail)?;
            let mut cases = Vec::new();
            let share = (budget.saturating_sub(2)
                         / d.ncons().max(1)).max(1);
            for con in d.cons() {
                let ct = case_type(&denv, &d, &pv, &con)
                    .map_err(GErr::K)?;
                let c = sample_at(g, sc, &ct, share, rng, depth + 1)?;
                cases.push((con.tag.clone(), c));
            }
            Ok(Term::Elim(Rc::new(var(&nm)), Rc::new(mt),
                          Rc::new(cases)))
        }
        _ => fail(),
    }
}

pub fn sample_goal(g: &mut Gen, sc: &Scope, goal: &Value,
                   rng: &mut Rng, min_budget: usize, tau: f64,
                   max_budget: usize, tries: usize)
                   -> Option<(Term, Term)> {
    for _ in 0..tries {
        let budget = (min_budget
                      + rng.expovariate(1.0 / tau) as usize)
            .min(max_budget);
        g.steps = 4000;
        let t = match sample_at(g, sc, goal, budget, rng, 0) {
            Ok(t) => t,
            Err(_) => continue,
        };
        match check(&sc.ctx, &sc.env, sc.l(), &t, goal) {
            Ok(et) => return Some((t, et)),
            Err(_) => continue,
        }
    }
    None
}
