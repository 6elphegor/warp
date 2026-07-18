//! Scope over the prelude globals, plus goal-local datatype hoisting
//! (ports generate.py's Scope / root_scope / register_local_data).

use crate::kernel::*;
use crate::prelude::Prelude;
use std::rc::Rc;

#[derive(Clone)]
pub struct Scope {
    pub vars: Vec<(String, Value)>,
    pub ctx: Env,
    pub env: Env,
    pub names: Vec<String>,
    pub defs: Vec<(String, Value)>,
}

impl Scope {
    pub fn l(&self) -> usize {
        self.names.len()
    }

    /// Signature string for enumeration cache keys: variable types plus
    /// let-bound definitions (a let enters by *definition*).
    pub fn sig(&self) -> String {
        let mut parts = Vec::new();
        for (nm, tv) in &self.vars {
            let q = quote(tv, self.l(), Some(&self.names))
                .map(|t| to_str(&t)).unwrap_or_else(|_| "?".into());
            parts.push(format!("{nm}:{q}"));
        }
        for (nm, vv) in &self.defs {
            let q = quote(vv, self.l(), Some(&self.names))
                .map(|t| to_str(&t)).unwrap_or_else(|_| "?".into());
            parts.push(format!("{nm}={q}"));
        }
        parts.join(";")
    }

    pub fn bind(&self, nm: &str, tv: Value) -> (Scope, Value) {
        let v = vvar(self.l());
        let mut vars = self.vars.clone();
        vars.push((nm.to_string(), tv.clone()));
        let mut names = self.names.clone();
        names.push(nm.to_string());
        (Scope { vars,
                 ctx: ext(&self.ctx, nm, tv),
                 env: ext(&self.env, nm, v.clone()),
                 names,
                 defs: self.defs.clone() },
         v)
    }

    /// Bind nm transparently to the value vv (no fresh level).
    pub fn bind_def(&self, nm: &str, tv: Value, vv: Value) -> Scope {
        let mut vars = self.vars.clone();
        vars.push((nm.to_string(), tv.clone()));
        let mut defs = self.defs.clone();
        defs.push((nm.to_string(), vv.clone()));
        Scope { vars,
                ctx: ext(&self.ctx, nm, tv),
                env: ext(&self.env, nm, vv),
                names: self.names.clone(),
                defs }
    }
}

pub fn root_scope(p: &Prelude, use_: &[String]) -> Scope {
    let mut vars = Vec::new();
    for nm in use_ {
        if let Some(tv) = p.ctx.get(nm) {
            vars.push((nm.clone(), tv.clone()));
        }
    }
    Scope { vars, ctx: p.ctx.clone(), env: p.env.clone(),
            names: Vec::new(), defs: Vec::new() }
}

// ---------------------------------------------------------------------------
// Goal-local datatypes: hoist each desc in an elaborated term to a
// root-scope name and register it, so readback is identity-preserving
// and motive synthesis can target it.
// ---------------------------------------------------------------------------

pub fn hoist_desc(sc: &mut Scope, d: &Rc<Desc>, hint: Option<&str>) {
    if lookup_data(d).is_some() {
        return;
    }
    let fvs = desc_fvs(d);
    if !fvs.iter().all(|x| sc.env.contains_key(x)) {
        return;
    }
    let base = hint.map(|s| s.to_string())
        .or_else(|| if d.name.is_empty() { None }
                 else { Some(d.name.clone()) })
        .unwrap_or_else(|| "T".to_string());
    let mut nm = base;
    while sc.ctx.contains_key(&nm) {
        nm.push('\'');
    }
    let mu = Term::Mu(d.clone());
    let t = match infer(&sc.ctx, &sc.env, sc.l(), &mu) {
        Ok((t, _)) => t,
        Err(_) => return,
    };
    let vv = match eval(&mu, &sc.env) {
        Ok(v) => v,
        Err(_) => return,
    };
    sc.ctx = ext(&sc.ctx, &nm, t);
    sc.env = ext(&sc.env, &nm, vv);
    register_data(d, &nm, vec![]);
}

pub fn register_local_data(t: &Term, sc: &mut Scope,
                           hint: Option<&str>) {
    match t {
        Term::Let(x, v, b) if matches!(**v, Term::Mu(_)) => {
            register_local_data(v, sc, Some(x));
            register_local_data(b, sc, None);
        }
        Term::Mu(d) => {
            hoist_desc(sc, d, hint);
            for (_, ty) in &d.indices {
                register_local_data(ty, sc, None);
            }
            for con in d.cons.borrow().iter() {
                for f in &con.fields {
                    match f {
                        Field::Arg(_, ty) =>
                            register_local_data(ty, sc, None),
                        Field::Rec(_, idxs) => {
                            for i in idxs {
                                register_local_data(i, sc, None);
                            }
                        }
                    }
                }
                for r in &con.res {
                    register_local_data(r, sc, None);
                }
            }
        }
        Term::Pi(_, a, b) | Term::App(a, b) | Term::Let(_, a, b)
        | Term::The(a, b) => {
            register_local_data(a, sc, None);
            register_local_data(b, sc, None);
        }
        Term::Lam(_, b) => register_local_data(b, sc, None),
        Term::Con(_, args) | Term::ConStar(_, args, _) => {
            for a in args.iter() {
                register_local_data(a, sc, None);
            }
        }
        Term::Elim(s, m, cs) => {
            register_local_data(s, sc, None);
            register_local_data(m, sc, None);
            for (_, c) in cs.iter() {
                register_local_data(c, sc, None);
            }
        }
        Term::U(_) | Term::Var(_) => {}
    }
}
