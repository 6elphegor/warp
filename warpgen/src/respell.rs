//! Respelling, ported from respell.py: meaning-preserving rewrites
//! into the erased syntax (ascriptions, single-use lets, redexes under
//! ascribed lambdas). Every result is kernel re-checked at the goal;
//! mu interiors are never rewritten (generative declarations).

use crate::kernel::*;
use crate::rng::{weighted, Rng};
use crate::scope::Scope;
use std::collections::HashSet;
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq)]
pub enum RwKind {
    TheRoot,
    TheIn,
    Let,
    Beta,
}

type Path = Vec<usize>;

/// (path, subterm) for every term position, root included. Child slots
/// are numbered per constructor; mu interiors are skipped.
fn sites(t: &Term, path: &Path, out: &mut Vec<(Path, Term)>) {
    out.push((path.clone(), t.clone()));
    let mut go = |i: usize, s: &Term| {
        let mut p = path.clone();
        p.push(i);
        sites(s, &p, out);
    };
    match t {
        Term::Pi(_, a, b) | Term::Let(_, a, b) | Term::The(a, b)
        | Term::App(a, b) => {
            go(0, a);
            go(1, b);
        }
        Term::Lam(_, b) => go(0, b),
        Term::Con(_, args) | Term::ConStar(_, args, _) => {
            for (i, a) in args.iter().enumerate() {
                go(i, a);
            }
        }
        Term::Elim(s, m, cs) => {
            go(0, s);
            go(1, m);
            for (i, (_, c)) in cs.iter().enumerate() {
                go(2 + i, c);
            }
        }
        Term::Var(_) | Term::U(_) | Term::Mu(_) => {}
    }
}

fn replace_at(t: &Term, path: &[usize], new: &Term) -> Term {
    if path.is_empty() {
        return new.clone();
    }
    let (i, rest) = (path[0], &path[1..]);
    match t {
        Term::Pi(x, a, b) => match i {
            0 => Term::Pi(x.clone(), Rc::new(replace_at(a, rest, new)),
                          b.clone()),
            _ => Term::Pi(x.clone(), a.clone(),
                          Rc::new(replace_at(b, rest, new))),
        },
        Term::Let(x, a, b) => match i {
            0 => Term::Let(x.clone(), Rc::new(replace_at(a, rest, new)),
                           b.clone()),
            _ => Term::Let(x.clone(), a.clone(),
                           Rc::new(replace_at(b, rest, new))),
        },
        Term::The(a, b) => match i {
            0 => Term::The(Rc::new(replace_at(a, rest, new)), b.clone()),
            _ => Term::The(a.clone(), Rc::new(replace_at(b, rest, new))),
        },
        Term::App(a, b) => match i {
            0 => Term::App(Rc::new(replace_at(a, rest, new)), b.clone()),
            _ => Term::App(a.clone(), Rc::new(replace_at(b, rest, new))),
        },
        Term::Lam(x, b) =>
            Term::Lam(x.clone(), Rc::new(replace_at(b, rest, new))),
        Term::Con(tag, args) => {
            let mut nargs = (**args).clone();
            nargs[i] = replace_at(&nargs[i], rest, new);
            Term::Con(tag.clone(), Rc::new(nargs))
        }
        Term::ConStar(tag, args, kinds) => {
            let mut nargs = (**args).clone();
            nargs[i] = replace_at(&nargs[i], rest, new);
            Term::ConStar(tag.clone(), Rc::new(nargs), kinds.clone())
        }
        Term::Elim(s, m, cs) => match i {
            0 => Term::Elim(Rc::new(replace_at(s, rest, new)),
                            m.clone(), cs.clone()),
            1 => Term::Elim(s.clone(),
                            Rc::new(replace_at(m, rest, new)),
                            cs.clone()),
            _ => {
                let mut ncs = (**cs).clone();
                let j = i - 2;
                ncs[j].1 = replace_at(&ncs[j].1, rest, new);
                Term::Elim(s.clone(), m.clone(), Rc::new(ncs))
            }
        },
        Term::Var(_) | Term::U(_) | Term::Mu(_) => t.clone(),
    }
}

/// Every name in t (free, bound, desc-referenced): capture avoidance.
fn names_in(t: &Term, out: &mut HashSet<String>) {
    match t {
        Term::Var(x) => {
            out.insert(x.clone());
        }
        Term::U(_) => {}
        Term::Pi(x, a, b) | Term::Let(x, a, b) => {
            out.insert(x.clone());
            names_in(a, out);
            names_in(b, out);
        }
        Term::Lam(x, b) => {
            out.insert(x.clone());
            names_in(b, out);
        }
        Term::App(a, b) | Term::The(a, b) => {
            names_in(a, out);
            names_in(b, out);
        }
        Term::Con(_, args) | Term::ConStar(_, args, _) => {
            for a in args.iter() {
                names_in(a, out);
            }
        }
        Term::Elim(s, m, cs) => {
            names_in(s, out);
            names_in(m, out);
            for (_, c) in cs.iter() {
                names_in(c, out);
            }
        }
        Term::Mu(d) => {
            out.extend(desc_fvs_raw(d));
        }
    }
}

fn fresh(sc: &Scope, ts: &[&Term]) -> String {
    let mut used: HashSet<String> =
        sc.ctx.keys().cloned().collect();
    for t in ts {
        names_in(t, &mut used);
    }
    let mut i = 0;
    loop {
        let nm = format!("w{i}");
        if !used.contains(&nm) {
            return nm;
        }
        i += 1;
    }
}

/// s's inferred type value, if s is closed over the scope's globals
/// and infers there. Site selection only; the re-check in respell()
/// is the authority.
fn infer_closed(sc: &Scope, s: &Term) -> Option<Value> {
    if matches!(s, Term::The(..)) {
        return None;
    }
    if !term_fvs(s).iter().all(|x| sc.ctx.contains_key(x)) {
        return None;
    }
    infer(&sc.ctx, &sc.env, sc.l(), s).ok().map(|(tv, _)| tv)
}

/// A re-spelled t, kernel-checked at goal: (term, elaborated).
pub fn respell(sc: &Scope, t: &Term, goal: &Value, rng: &mut Rng,
               kind: Option<RwKind>, tries: usize)
               -> Option<(Term, Term)> {
    let l = sc.l();
    let goal_t = quote(goal, l, Some(&sc.names)).ok()?;
    let mut all = Vec::new();
    sites(t, &Vec::new(), &mut all);
    let cands: Vec<(Path, Term, Value)> = all.into_iter()
        .filter_map(|(p, s)| infer_closed(sc, &s).map(|tv| (p, s, tv)))
        .collect();
    let rws: Vec<(RwKind, f64)> = [
        (RwKind::TheRoot, 1.0), (RwKind::TheIn, 1.4),
        (RwKind::Let, 1.0), (RwKind::Beta, 1.0)]
        .into_iter()
        .filter(|(k, _)| kind.is_none() || kind == Some(*k))
        .collect();
    for _ in 0..tries {
        let rw = *weighted(rng, &rws);
        let nt = match rw {
            RwKind::TheRoot => {
                if matches!(t, Term::The(..)) {
                    continue;
                }
                Term::The(Rc::new(goal_t.clone()), Rc::new(t.clone()))
            }
            RwKind::TheIn => {
                if cands.is_empty() {
                    continue;
                }
                let (p, s, tv) = rng.choice(&cands);
                let ty = match quote(tv, l, Some(&sc.names)) {
                    Ok(q) => q,
                    Err(_) => continue,
                };
                replace_at(t, p,
                           &Term::The(Rc::new(ty), Rc::new(s.clone())))
            }
            RwKind::Let | RwKind::Beta => {
                let picks: Vec<&(Path, Term, Value)> = cands.iter()
                    .filter(|(_, s, _)| !matches!(s, Term::Var(_)))
                    .collect();
                if picks.is_empty() {
                    continue;
                }
                let (p, s, tv) = picks[rng.randrange(picks.len())];
                let x = fresh(sc, &[t, &goal_t]);
                let b = replace_at(t, p, &var(&x));
                if rw == RwKind::Let {
                    Term::Let(x, Rc::new(s.clone()), Rc::new(b))
                } else {
                    let ty = match quote(tv, l, Some(&sc.names)) {
                        Ok(q) => q,
                        Err(_) => continue,
                    };
                    Term::App(
                        Rc::new(Term::The(
                            Rc::new(Term::Pi(x.clone(), Rc::new(ty),
                                             Rc::new(goal_t.clone()))),
                            Rc::new(Term::Lam(x, Rc::new(b))))),
                        Rc::new(s.clone()))
                }
            }
        };
        if let Ok(et) = check(&sc.ctx, &sc.env, l, &nt, goal) {
            return Some((nt, et));
        }
    }
    None
}
