//! Warp kernel, a faithful port of kernel.py: NbE evaluation, untyped
//! conversion with function eta, bidirectional checking, and one data
//! mechanism (mu / con / elim with indexed families). Datatypes are
//! generative: identity is the elaborated desc's allocation (Rc
//! pointer), never its structure. The printer matches the Python
//! kernel's `to_str` byte for byte so corpora cross-check.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub enum Err {
    Type(String),
    Fuel,
}

pub type R<T> = Result<T, Err>;

pub fn terr<T>(m: impl Into<String>) -> R<T> {
    Err(Err::Type(m.into()))
}

thread_local! {
    static FUEL: Cell<i64> = const { Cell::new(100_000_000) };
    static REGISTRY: RefCell<HashMap<usize, (String, Vec<String>, Rc<Desc>)>> =
        RefCell::new(HashMap::new());
}

pub fn set_fuel(n: i64) {
    FUEL.with(|f| f.set(n));
}

pub fn tick() -> R<()> {
    FUEL.with(|f| {
        let n = f.get() - 1;
        f.set(n);
        if n < 0 { Err(Err::Fuel) } else { Ok(()) }
    })
}

// ---------------------------------------------------------------------------
// Terms and descs.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Arg,
    Rec,
}

#[derive(Clone)]
pub enum Field {
    Arg(String, Term),
    Rec(String, Vec<Term>),
}

impl Field {
    pub fn name(&self) -> &str {
        match self {
            Field::Arg(n, _) | Field::Rec(n, _) => n,
        }
    }
    pub fn kind(&self) -> Kind {
        match self {
            Field::Arg(..) => Kind::Arg,
            Field::Rec(..) => Kind::Rec,
        }
    }
}

#[derive(Clone)]
pub struct ConDecl {
    pub tag: String,
    pub fields: Vec<Field>,
    pub res: Vec<Term>,
}

pub struct Desc {
    pub name: String,
    pub indices: Vec<(String, Term)>,
    pub cons: RefCell<Vec<ConDecl>>,
    fv: OnceCell<Rc<HashSet<String>>>,
}

impl Desc {
    pub fn new(name: String, indices: Vec<(String, Term)>,
               cons: Vec<ConDecl>) -> Rc<Desc> {
        Rc::new(Desc { name, indices, cons: RefCell::new(cons),
                       fv: OnceCell::new() })
    }
    pub fn cons(&self) -> Vec<ConDecl> {
        self.cons.borrow().clone()
    }
    pub fn ncons(&self) -> usize {
        self.cons.borrow().len()
    }
}

#[derive(Clone)]
pub enum Term {
    U(u32),
    Var(String),
    Pi(String, Rc<Term>, Rc<Term>),
    Lam(String, Rc<Term>),
    App(Rc<Term>, Rc<Term>),
    Let(String, Rc<Term>, Rc<Term>),
    The(Rc<Term>, Rc<Term>),
    Mu(Rc<Desc>),
    Con(String, Rc<Vec<Term>>),
    ConStar(String, Rc<Vec<Term>>, Rc<Vec<Kind>>),
    Elim(Rc<Term>, Rc<Term>, Rc<Vec<(String, Term)>>),
}

pub fn var(s: &str) -> Term {
    Term::Var(s.to_string())
}

// ---------------------------------------------------------------------------
// Values. A closure is (env, body) or one of the defunctionalized
// type-telescope builders (mu type, motive type, case type).
// ---------------------------------------------------------------------------

pub type Env = Rc<HashMap<String, Value>>;

pub fn env_new() -> Env {
    Rc::new(HashMap::new())
}

pub fn ext(env: &Env, x: &str, v: Value) -> Env {
    let mut m: HashMap<String, Value> = (**env).clone();
    m.insert(x.to_string(), v);
    Rc::new(m)
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Head {
    Lvl(usize),
    Free(String),
}

#[derive(Clone)]
pub enum Sp {
    App(Value),
    Elim(Rc<Value>, Rc<Vec<(String, (Env, Rc<Term>))>>),
}

pub struct CaseSt {
    pub denv: Env,
    pub d: Rc<Desc>,
    pub pv: Value,
    pub con: ConDecl,
}

#[derive(Clone)]
pub enum Clo {
    T(Env, Rc<Term>),
    MuTy { d: Rc<Desc>, env: Env, i: usize, lev: u32 },
    ConstU(u32),
    MotiveTy { d: Rc<Desc>, denv: Env, env: Env, i: usize,
               acc: Rc<Vec<Value>>, lev: u32 },
    CaseGo { st: Rc<CaseSt>, i: usize, fe: Env, vals: Rc<Vec<Value>> },
    CaseIh { st: Rc<CaseSt>, i: usize, fe: Env, vals: Rc<Vec<Value>>,
             v: Rc<Value> },
}

#[derive(Clone)]
pub enum Value {
    VU(u32),
    VPi(String, Rc<Value>, Clo),
    VLam(String, Clo),
    VMu(Rc<Desc>, Env, Rc<Vec<Value>>),
    VCon(String, Rc<Vec<Value>>, Rc<Vec<Kind>>),
    VNe(Head, Rc<Vec<Sp>>),
}

pub fn vvar(l: usize) -> Value {
    Value::VNe(Head::Lvl(l), Rc::new(vec![]))
}

pub fn vfree(name: &str) -> Value {
    Value::VNe(Head::Free(name.to_string()), Rc::new(vec![]))
}

fn push<T: Clone>(xs: &Rc<Vec<T>>, x: T) -> Rc<Vec<T>> {
    let mut v = (**xs).clone();
    v.push(x);
    Rc::new(v)
}

pub fn capply(x: &str, clo: &Clo, v: Value) -> R<Value> {
    match clo {
        Clo::T(env, body) => eval(body, &ext(env, x, v)),
        Clo::MuTy { d, env, i, lev } =>
            mu_ty(d, &ext(env, x, v), i + 1, *lev),
        Clo::ConstU(l) => Ok(Value::VU(*l)),
        Clo::MotiveTy { d, denv, env, i, acc, lev } =>
            motive_ty(d, denv, &ext(env, x, v.clone()), i + 1,
                      &push(acc, v), *lev),
        Clo::CaseGo { st, i, fe, vals } => {
            let f = &st.con.fields[*i];
            match f {
                Field::Arg(nm, _) => case_go(
                    st, i + 1, &ext(fe, nm, v.clone()), &push(vals, v)),
                Field::Rec(nm, idxs) => {
                    let mut ivs = Vec::new();
                    for t in idxs {
                        ivs.push(eval(t, fe)?);
                    }
                    ivs.push(v.clone());
                    let ih_ty = vapps(st.pv.clone(), ivs)?;
                    Ok(Value::VPi(
                        format!("{nm}.ih"), Rc::new(ih_ty),
                        Clo::CaseIh { st: st.clone(), i: *i,
                                      fe: fe.clone(), vals: vals.clone(),
                                      v: Rc::new(v) }))
                }
            }
        }
        Clo::CaseIh { st, i, fe, vals, v } => {
            let nm = st.con.fields[*i].name();
            case_go(st, i + 1, &ext(fe, nm, (**v).clone()),
                    &push(vals, (**v).clone()))
        }
    }
}

pub fn mu_ty(d: &Rc<Desc>, env: &Env, i: usize, lev: u32) -> R<Value> {
    if i == d.indices.len() {
        return Ok(Value::VU(lev));
    }
    let (nm, t) = &d.indices[i];
    Ok(Value::VPi(nm.clone(), Rc::new(eval(t, env)?),
                  Clo::MuTy { d: d.clone(), env: env.clone(), i, lev }))
}

pub fn motive_ty(d: &Rc<Desc>, denv: &Env, env: &Env, i: usize,
                 acc: &Rc<Vec<Value>>, lev: u32) -> R<Value> {
    if i == d.indices.len() {
        let selfb = Value::VMu(d.clone(), denv.clone(), Rc::new(vec![]));
        let dom = vapps(selfb, (**acc).clone())?;
        return Ok(Value::VPi("x".into(), Rc::new(dom), Clo::ConstU(lev)));
    }
    let (nm, t) = &d.indices[i];
    Ok(Value::VPi(nm.clone(), Rc::new(eval(t, env)?),
                  Clo::MotiveTy { d: d.clone(), denv: denv.clone(),
                                  env: env.clone(), i,
                                  acc: acc.clone(), lev }))
}

pub fn case_go(st: &Rc<CaseSt>, i: usize, fe: &Env,
               vals: &Rc<Vec<Value>>) -> R<Value> {
    if i == st.con.fields.len() {
        let mut ivs = Vec::new();
        for r in &st.con.res {
            ivs.push(eval(r, fe)?);
        }
        let kinds: Vec<Kind> =
            st.con.fields.iter().map(|f| f.kind()).collect();
        ivs.push(Value::VCon(st.con.tag.clone(), vals.clone(),
                             Rc::new(kinds)));
        return vapps(st.pv.clone(), ivs);
    }
    match &st.con.fields[i] {
        Field::Arg(nm, t) => Ok(Value::VPi(
            nm.clone(), Rc::new(eval(t, fe)?),
            Clo::CaseGo { st: st.clone(), i, fe: fe.clone(),
                          vals: vals.clone() })),
        Field::Rec(nm, idxs) => {
            let selfb = Value::VMu(st.d.clone(), st.denv.clone(),
                                   Rc::new(vec![]));
            let mut ivs = Vec::new();
            for t in idxs {
                ivs.push(eval(t, fe)?);
            }
            let dom = vapps(selfb, ivs)?;
            Ok(Value::VPi(
                nm.clone(), Rc::new(dom),
                Clo::CaseGo { st: st.clone(), i, fe: fe.clone(),
                              vals: vals.clone() }))
        }
    }
}

pub fn case_type(denv: &Env, d: &Rc<Desc>, pv: &Value,
                 con: &ConDecl) -> R<Value> {
    let st = Rc::new(CaseSt { denv: denv.clone(), d: d.clone(),
                              pv: pv.clone(), con: con.clone() });
    case_go(&st, 0, denv, &Rc::new(vec![]))
}

// ---------------------------------------------------------------------------
// Evaluation.
// ---------------------------------------------------------------------------

pub fn eval(t: &Term, env: &Env) -> R<Value> {
    tick()?;
    match t {
        Term::U(l) => Ok(Value::VU(*l)),
        Term::Var(x) => match env.get(x) {
            Some(v) => Ok(v.clone()),
            None => terr(format!("unbound variable {x}")),
        },
        Term::Pi(x, a, b) => Ok(Value::VPi(
            x.clone(), Rc::new(eval(a, env)?),
            Clo::T(env.clone(), b.clone()))),
        Term::Lam(x, b) =>
            Ok(Value::VLam(x.clone(), Clo::T(env.clone(), b.clone()))),
        Term::App(f, a) => vapp(eval(f, env)?, eval(a, env)?),
        Term::Let(x, v, b) => {
            let vv = eval(v, env)?;
            eval(b, &ext(env, x, vv))
        }
        Term::The(_, e) => eval(e, env),
        Term::Mu(d) =>
            Ok(Value::VMu(d.clone(), env.clone(), Rc::new(vec![]))),
        Term::ConStar(tag, args, kinds) => {
            let mut vs = Vec::new();
            for a in args.iter() {
                vs.push(eval(a, env)?);
            }
            Ok(Value::VCon(tag.clone(), Rc::new(vs), kinds.clone()))
        }
        Term::Elim(s, m, cases) => {
            let sv = eval(s, env)?;
            let mv = eval(m, env)?;
            let cs: Vec<(String, (Env, Rc<Term>))> = cases.iter()
                .map(|(k, c)| (k.clone(),
                               (env.clone(), Rc::new(c.clone()))))
                .collect();
            velim(sv, &mv, &Rc::new(cs))
        }
        Term::Con(..) => terr("unelaborated con reached eval"),
    }
}

pub fn vapp(f: Value, a: Value) -> R<Value> {
    tick()?;
    match f {
        Value::VLam(x, clo) => capply(&x, &clo, a),
        Value::VMu(d, env, idx) => Ok(Value::VMu(d, env, push(&idx, a))),
        Value::VNe(h, sp) => Ok(Value::VNe(h, push(&sp, Sp::App(a)))),
        _ => terr("applying a non-function value"),
    }
}

pub fn vapps(mut f: Value, args: Vec<Value>) -> R<Value> {
    for a in args {
        f = vapp(f, a)?;
    }
    Ok(f)
}

pub fn velim(s: Value, p: &Value,
             cases: &Rc<Vec<(String, (Env, Rc<Term>))>>) -> R<Value> {
    tick()?;
    match s {
        Value::VCon(tag, args, kinds) => {
            let (env, ct) = cases.iter()
                .find(|(k, _)| *k == tag)
                .map(|(_, c)| c.clone())
                .ok_or_else(|| Err::Type(format!("no case {tag}")))?;
            let mut f = eval(&ct, &env)?;
            for (a, k) in args.iter().zip(kinds.iter()) {
                f = vapp(f, a.clone())?;
                if *k == Kind::Rec {
                    f = vapp(f, velim(a.clone(), p, cases)?)?;
                }
            }
            Ok(f)
        }
        Value::VNe(h, sp) => Ok(Value::VNe(
            h, push(&sp, Sp::Elim(Rc::new(p.clone()), cases.clone())))),
        _ => terr("elim of a non-data value"),
    }
}

// ---------------------------------------------------------------------------
// Free variables.
// ---------------------------------------------------------------------------

pub fn term_fvs(t: &Term) -> HashSet<String> {
    let mut out = HashSet::new();
    fvs_into(t, &mut out);
    out
}

fn fvs_into(t: &Term, out: &mut HashSet<String>) {
    match t {
        Term::Var(x) => {
            out.insert(x.clone());
        }
        Term::U(_) => {}
        Term::Pi(x, a, b) | Term::Let(x, a, b) => {
            fvs_into(a, out);
            let mut bs = term_fvs(b);
            bs.remove(x);
            out.extend(bs);
        }
        Term::Lam(x, b) => {
            let mut bs = term_fvs(b);
            bs.remove(x);
            out.extend(bs);
        }
        Term::App(a, b) | Term::The(a, b) => {
            fvs_into(a, out);
            fvs_into(b, out);
        }
        Term::Con(_, args) | Term::ConStar(_, args, _) => {
            for a in args.iter() {
                fvs_into(a, out);
            }
        }
        Term::Elim(s, m, cs) => {
            fvs_into(s, out);
            fvs_into(m, out);
            for (_, c) in cs.iter() {
                fvs_into(c, out);
            }
        }
        Term::Mu(d) => {
            out.extend(desc_fvs_raw(d));
        }
    }
}

pub fn desc_fvs_raw(d: &Desc) -> HashSet<String> {
    let mut fv = HashSet::new();
    let mut bound: HashSet<String> = HashSet::new();
    for (nm, t) in &d.indices {
        for x in term_fvs(t) {
            if !bound.contains(&x) {
                fv.insert(x);
            }
        }
        bound.insert(nm.clone());
    }
    for con in d.cons.borrow().iter() {
        let mut b: HashSet<String> = HashSet::new();
        for f in &con.fields {
            let ts: Vec<&Term> = match f {
                Field::Arg(_, t) => vec![t],
                Field::Rec(_, idxs) => idxs.iter().collect(),
            };
            for t in ts {
                for x in term_fvs(t) {
                    if !b.contains(&x) {
                        fv.insert(x);
                    }
                }
            }
            b.insert(f.name().to_string());
        }
        for r in &con.res {
            for x in term_fvs(r) {
                if !b.contains(&x) {
                    fv.insert(x);
                }
            }
        }
    }
    fv
}

pub fn desc_fvs(d: &Rc<Desc>) -> Rc<HashSet<String>> {
    d.fv.get_or_init(|| Rc::new(desc_fvs_raw(d))).clone()
}

// ---------------------------------------------------------------------------
// Conversion.
// ---------------------------------------------------------------------------

pub fn conv(a: &Value, b: &Value, l: usize) -> R<bool> {
    tick()?;
    use Value::*;
    match (a, b) {
        (VU(x), VU(y)) => Ok(x == y),
        (VPi(xa, da, ca), VPi(xb, db, cb)) => {
            if !conv(da, db, l)? {
                return Ok(false);
            }
            let x = vvar(l);
            conv(&capply(xa, ca, x.clone())?, &capply(xb, cb, x)?, l + 1)
        }
        _ if matches!(a, VLam(..)) || matches!(b, VLam(..)) => {
            let x = vvar(l);
            conv(&vapp(a.clone(), x.clone())?, &vapp(b.clone(), x)?, l + 1)
        }
        (VMu(da, ea, ia), VMu(db, eb, ib)) => {
            if !Rc::ptr_eq(da, db) || ia.len() != ib.len() {
                return Ok(false);
            }
            let mut names: Vec<String> =
                desc_fvs(da).iter().cloned().collect();
            names.sort();
            for nm in &names {
                let (va, vb) = match (ea.get(nm), eb.get(nm)) {
                    (Some(x), Some(y)) => (x, y),
                    _ => return terr(format!("desc env missing {nm}")),
                };
                if !conv(va, vb, l)? {
                    return Ok(false);
                }
            }
            for (x, y) in ia.iter().zip(ib.iter()) {
                if !conv(x, y, l)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (VCon(ta, aa, _), VCon(tb, ab, _)) => {
            if ta != tb || aa.len() != ab.len() {
                return Ok(false);
            }
            for (x, y) in aa.iter().zip(ab.iter()) {
                if !conv(x, y, l)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (VNe(ha, sa), VNe(hb, sb)) => {
            if ha != hb || sa.len() != sb.len() {
                return Ok(false);
            }
            for (ea, eb) in sa.iter().zip(sb.iter()) {
                match (ea, eb) {
                    (Sp::App(x), Sp::App(y)) => {
                        if !conv(x, y, l)? {
                            return Ok(false);
                        }
                    }
                    (Sp::Elim(pa, ca), Sp::Elim(pb, cb)) => {
                        if !conv(pa, pb, l)? {
                            return Ok(false);
                        }
                        let mut ta: Vec<&String> =
                            ca.iter().map(|(k, _)| k).collect();
                        let mut tb: Vec<&String> =
                            cb.iter().map(|(k, _)| k).collect();
                        ta.sort();
                        tb.sort();
                        if ta != tb {
                            return Ok(false);
                        }
                        for (tag, (env_a, ct_a)) in ca.iter() {
                            let (env_b, ct_b) = &cb.iter()
                                .find(|(k, _)| k == tag).unwrap().1;
                            let va = eval(ct_a, env_a)?;
                            let vb = eval(ct_b, env_b)?;
                            if !conv(&va, &vb, l)? {
                                return Ok(false);
                            }
                        }
                    }
                    _ => return Ok(false),
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

// ---------------------------------------------------------------------------
// Registry and readback.
// ---------------------------------------------------------------------------

pub fn register_data(d: &Rc<Desc>, name: &str, params: Vec<String>) {
    REGISTRY.with(|r| {
        r.borrow_mut().insert(
            Rc::as_ptr(d) as usize,
            (name.to_string(), params, d.clone()));
    });
}

pub fn lookup_data(d: &Rc<Desc>) -> Option<(String, Vec<String>)> {
    REGISTRY.with(|r| r.borrow().get(&(Rc::as_ptr(d) as usize))
                  .map(|(n, p, _)| (n.clone(), p.clone())))
}

pub fn quote(v: &Value, l: usize, names: Option<&[String]>) -> R<Term> {
    tick()?;
    match v {
        Value::VU(u) => Ok(Term::U(*u)),
        Value::VPi(x, dom, clo) => {
            let nm = format!("%{l}");
            let body = capply(x, clo, vvar(l))?;
            Ok(Term::Pi(nm, Rc::new(quote(dom, l, names)?),
                        Rc::new(quote(&body, l + 1, names)?)))
        }
        Value::VLam(_, _) => {
            let nm = format!("%{l}");
            let body = vapp(v.clone(), vvar(l))?;
            Ok(Term::Lam(nm, Rc::new(quote(&body, l + 1, names)?)))
        }
        Value::VCon(tag, args, _) => {
            let mut out = Vec::new();
            for a in args.iter() {
                out.push(quote(a, l, names)?);
            }
            Ok(Term::Con(tag.clone(), Rc::new(out)))
        }
        Value::VMu(d, env, idx) => {
            let mut t = match lookup_data(d) {
                Some((name, params)) => {
                    let mut t = var(&name);
                    for p in &params {
                        let pv = env.get(p).ok_or_else(
                            || Err::Type(format!("param {p} missing")))?;
                        t = Term::App(Rc::new(t),
                                      Rc::new(quote(pv, l, names)?));
                    }
                    t
                }
                None => Term::Mu(quote_desc(d, env, l, names)?),
            };
            for i in idx.iter() {
                t = Term::App(Rc::new(t), Rc::new(quote(i, l, names)?));
            }
            Ok(t)
        }
        Value::VNe(h, sp) => {
            let mut t = match h {
                Head::Free(nm) => var(nm),
                Head::Lvl(k) => match names {
                    Some(ns) if *k < ns.len() => var(&ns[*k]),
                    _ => var(&format!("%{k}")),
                },
            };
            for e in sp.iter() {
                match e {
                    Sp::App(a) => {
                        t = Term::App(Rc::new(t),
                                      Rc::new(quote(a, l, names)?));
                    }
                    Sp::Elim(p, cs) => {
                        let mut qcs = Vec::new();
                        for (tag, (env, ct)) in cs.iter() {
                            let cv = eval(ct, env)?;
                            qcs.push((tag.clone(), quote(&cv, l, names)?));
                        }
                        t = Term::Elim(Rc::new(t),
                                       Rc::new(quote(p, l, names)?),
                                       Rc::new(qcs));
                    }
                }
            }
            Ok(t)
        }
    }
}

pub fn quote_desc(d: &Rc<Desc>, env: &Env, l: usize,
                  names: Option<&[String]>) -> R<Rc<Desc>> {
    let mut e = env.clone();
    let mut ll = l;
    let mut indices = Vec::new();
    for (nm, t) in &d.indices {
        let tv = eval(t, &e)?;
        indices.push((nm.clone(), quote(&tv, ll, names)?));
        e = ext(&e, nm, vvar(ll));
        ll += 1;
    }
    let mut cons = Vec::new();
    for con in d.cons.borrow().iter() {
        let mut fe = e.clone();
        let mut fl = ll;
        let mut nf = Vec::new();
        for f in &con.fields {
            match f {
                Field::Arg(nm, t) => {
                    let tv = eval(t, &fe)?;
                    nf.push(Field::Arg(nm.clone(),
                                       quote(&tv, fl, names)?));
                    fe = ext(&fe, nm, vvar(fl));
                }
                Field::Rec(nm, idxs) => {
                    let mut qs = Vec::new();
                    for i in idxs {
                        let iv = eval(i, &fe)?;
                        qs.push(quote(&iv, fl, names)?);
                    }
                    nf.push(Field::Rec(nm.clone(), qs));
                    fe = ext(&fe, nm, vvar(fl));
                }
            }
            fl += 1;
        }
        let mut nres = Vec::new();
        for r in &con.res {
            let rv = eval(r, &fe)?;
            nres.push(quote(&rv, fl, names)?);
        }
        cons.push(ConDecl { tag: con.tag.clone(), fields: nf, res: nres });
    }
    Ok(Desc::new(d.name.clone(), indices, cons))
}

// ---------------------------------------------------------------------------
// Bidirectional checking. ctx maps names to type values; env maps names
// to values (neutrals for locals); l is the next fresh level.
// ---------------------------------------------------------------------------

pub fn infer(ctx: &Env, env: &Env, l: usize, t: &Term)
             -> R<(Value, Term)> {
    match t {
        Term::Var(x) => match ctx.get(x) {
            Some(tv) => Ok((tv.clone(), t.clone())),
            None => terr(format!("unbound variable {x}")),
        },
        Term::U(u) => Ok((Value::VU(u + 1), t.clone())),
        Term::Pi(x, a, b) => {
            let (la, ea) = infer_type(ctx, env, l, a)?;
            let av = eval(&ea, env)?;
            let (lb, eb) = infer_type(&ext(ctx, x, av),
                                      &ext(env, x, vvar(l)), l + 1, b)?;
            Ok((Value::VU(la.max(lb)),
                Term::Pi(x.clone(), Rc::new(ea), Rc::new(eb))))
        }
        Term::App(f, a) => {
            let (ft, ef) = infer(ctx, env, l, f)?;
            match ft {
                Value::VPi(x, dom, clo) => {
                    let ea = check(ctx, env, l, a, &dom)?;
                    let av = eval(&ea, env)?;
                    Ok((capply(&x, &clo, av)?,
                        Term::App(Rc::new(ef), Rc::new(ea))))
                }
                _ => terr("applying a non-function"),
            }
        }
        Term::Let(x, v, b) => {
            let (vt, ev) = infer(ctx, env, l, v)?;
            let vv = eval(&ev, env)?;
            let (bt, eb) = infer(&ext(ctx, x, vt), &ext(env, x, vv),
                                 l, b)?;
            Ok((bt, Term::Let(x.clone(), Rc::new(ev), Rc::new(eb))))
        }
        Term::The(ty, e) => {
            let (_, et) = infer_type(ctx, env, l, ty)?;
            let tv = eval(&et, env)?;
            let ee = check(ctx, env, l, e, &tv)?;
            Ok((tv, Term::The(Rc::new(et), Rc::new(ee))))
        }
        Term::Mu(d) => {
            let (lev, ed) = check_desc(ctx, env, l, d)?;
            Ok((mu_ty(&ed, env, 0, lev)?, Term::Mu(ed)))
        }
        Term::Elim(..) => infer_elim(ctx, env, l, t),
        Term::Lam(..) | Term::Con(..) | Term::ConStar(..) =>
            terr("needs a goal type (checking position)"),
    }
}

pub fn infer_type(ctx: &Env, env: &Env, l: usize, t: &Term)
                  -> R<(u32, Term)> {
    let (tv, et) = infer(ctx, env, l, t)?;
    match tv {
        Value::VU(u) => Ok((u, et)),
        _ => terr("expected a type"),
    }
}

pub fn check(ctx: &Env, env: &Env, l: usize, t: &Term, goal: &Value)
             -> R<Term> {
    match t {
        Term::Lam(x, b) => match goal {
            Value::VPi(gx, dom, clo) => {
                let xv = vvar(l);
                let body_goal = capply(gx, clo, xv.clone())?;
                let eb = check(&ext(ctx, x, (**dom).clone()),
                               &ext(env, x, xv), l + 1, b, &body_goal)?;
                Ok(Term::Lam(x.clone(), Rc::new(eb)))
            }
            _ => terr("lambda checked against a non-Pi type"),
        },
        Term::Con(tag, args) | Term::ConStar(tag, args, _) => {
            let (d, denv, idx) = mu_parts(goal)?;
            let con = d.cons().into_iter().find(|c| c.tag == *tag)
                .ok_or_else(|| Err::Type(
                    format!("no constructor {tag} in {}", d.name)))?;
            if args.len() != con.fields.len() {
                return terr(format!("constructor {tag} arity mismatch"));
            }
            let selfb = Value::VMu(d.clone(), denv.clone(),
                                   Rc::new(vec![]));
            let mut fe = denv.clone();
            let mut eargs = Vec::new();
            let mut kinds = Vec::new();
            for (a, f) in args.iter().zip(con.fields.iter()) {
                let tv = match f {
                    Field::Arg(_, ft) => eval(ft, &fe)?,
                    Field::Rec(_, idxs) => {
                        let mut ivs = Vec::new();
                        for i in idxs {
                            ivs.push(eval(i, &fe)?);
                        }
                        vapps(selfb.clone(), ivs)?
                    }
                };
                let ea = check(ctx, env, l, a, &tv)?;
                fe = ext(&fe, f.name(), eval(&ea, env)?);
                eargs.push(ea);
                kinds.push(f.kind());
            }
            for (g, r) in idx.iter().zip(con.res.iter()) {
                if !conv(&eval(r, &fe)?, g, l)? {
                    return terr(format!(
                        "constructor {tag}: result index mismatch"));
                }
            }
            Ok(Term::ConStar(tag.clone(), Rc::new(eargs),
                             Rc::new(kinds)))
        }
        Term::Let(x, v, b) => {
            let (vt, ev) = infer(ctx, env, l, v)?;
            let vv = eval(&ev, env)?;
            let eb = check(&ext(ctx, x, vt), &ext(env, x, vv), l, b,
                           goal)?;
            Ok(Term::Let(x.clone(), Rc::new(ev), Rc::new(eb)))
        }
        _ => {
            let (tv, et) = infer(ctx, env, l, t)?;
            if !conv(&tv, goal, l)? {
                return terr(format!(
                    "type mismatch: got {}, want {}",
                    to_str(&quote(&tv, l, None)?),
                    to_str(&quote(goal, l, None)?)));
            }
            Ok(et)
        }
    }
}

pub fn mu_parts(goal: &Value) -> R<(Rc<Desc>, Env, Vec<Value>)> {
    match goal {
        Value::VMu(d, env, idx) if idx.len() == d.indices.len() =>
            Ok((d.clone(), env.clone(), (**idx).clone())),
        _ => terr("expected a fully applied datatype"),
    }
}

pub fn check_desc(ctx: &Env, env: &Env, l: usize, d: &Rc<Desc>)
                  -> R<(u32, Rc<Desc>)> {
    let mut lev = 0u32;
    let mut ictx = ctx.clone();
    let mut ienv = env.clone();
    let mut il = l;
    let mut eindices = Vec::new();
    for (nm, t) in &d.indices {
        let (li, et) = infer_type(&ictx, &ienv, il, t)?;
        lev = lev.max(li);
        let tv = eval(&et, &ienv)?;
        eindices.push((nm.clone(), et));
        ictx = ext(&ictx, nm, tv);
        ienv = ext(&ienv, nm, vvar(il));
        il += 1;
    }
    // The elaborated desc exists before its cons are filled so the
    // self type can reference it: desc identity is type identity.
    let ed = Desc::new(d.name.clone(), eindices, vec![]);
    let _ = ed.fv.set(Rc::new(desc_fvs_raw(d)));
    let selfb = Value::VMu(ed.clone(), env.clone(), Rc::new(vec![]));
    for con in d.cons.borrow().iter() {
        let mut fctx = ctx.clone();
        let mut fenv = env.clone();
        let mut fl = l;
        let mut efs = Vec::new();
        for f in &con.fields {
            let tv = match f {
                Field::Arg(nm, t) => {
                    let (lf, et) = infer_type(&fctx, &fenv, fl, t)?;
                    lev = lev.max(lf);
                    let tv = eval(&et, &fenv)?;
                    efs.push(Field::Arg(nm.clone(), et));
                    tv
                }
                Field::Rec(nm, idxs) => {
                    let eis = check_indices(&fctx, &fenv, fl, idxs,
                                            &ed, env)?;
                    let mut ivs = Vec::new();
                    for i in &eis {
                        ivs.push(eval(i, &fenv)?);
                    }
                    efs.push(Field::Rec(nm.clone(), eis));
                    vapps(selfb.clone(), ivs)?
                }
            };
            fctx = ext(&fctx, f.name(), tv);
            fenv = ext(&fenv, f.name(), vvar(fl));
            fl += 1;
        }
        let eres = check_indices(&fctx, &fenv, fl, &con.res, &ed, env)?;
        ed.cons.borrow_mut().push(
            ConDecl { tag: con.tag.clone(), fields: efs, res: eres });
    }
    Ok((lev, ed))
}

pub fn check_indices(ctx: &Env, env: &Env, l: usize, terms: &[Term],
                     ed: &Rc<Desc>, denv: &Env) -> R<Vec<Term>> {
    if terms.len() != ed.indices.len() {
        return terr(format!("{}: index arity mismatch", ed.name));
    }
    let mut e = denv.clone();
    let mut out = Vec::new();
    for (tm, (nm, t)) in terms.iter().zip(ed.indices.iter()) {
        let tv = eval(t, &e)?;
        let et = check(ctx, env, l, tm, &tv)?;
        e = ext(&e, nm, eval(&et, env)?);
        out.push(et);
    }
    Ok(out)
}

/// The universe a Pi-chain value lands in; error otherwise.
pub fn terminal_level_v(tv: &Value, l: usize) -> R<u32> {
    let mut tv = tv.clone();
    let mut k = l + 4096;
    loop {
        match &tv {
            Value::VPi(x, _, clo) => {
                tv = capply(x, clo, vvar(k))?;
                k += 1;
            }
            Value::VU(u) => return Ok(*u),
            _ => return terr("motive must target a universe"),
        }
    }
}

/// The motive's target universe, derived rather than annotated. Peel
/// the motive's lams through the index-and-scrutinee telescope (whose
/// types are known from the scrutinee's datatype before any level is
/// needed), then infer what remains; the level is the terminal
/// universe of that inferred type. Handles full-arity lams (the
/// generated shape), eta-short lams with inferable bodies, and
/// non-lam motives (variables, ascriptions, spines) uniformly.
fn motive_level(ctx: &Env, env: &Env, l: usize, m: &Term,
                d: &Rc<Desc>, denv: &Env) -> R<u32> {
    let selfb = Value::VMu(d.clone(), denv.clone(), Rc::new(vec![]));
    let mut e = denv.clone();
    let mut fctx = ctx.clone();
    let mut fenv = env.clone();
    let mut fl = l;
    let mut acc: Vec<Value> = Vec::new();
    let mut m = m;
    let mut i = 0;
    while let Term::Lam(x, b) = m {
        let tv = if i < d.indices.len() {
            let (nm, ty) = &d.indices[i];
            let tv = eval(ty, &e)?;
            let xv = vvar(fl);
            e = ext(&e, nm, xv.clone());
            acc.push(xv);
            tv
        } else {
            vapps(selfb.clone(), acc.clone())?
        };
        let xv = vvar(fl);
        fctx = ext(&fctx, x, tv);
        fenv = ext(&fenv, x, xv);
        fl += 1;
        m = b;
        i += 1;
        if i == d.indices.len() + 1 {
            break;
        }
    }
    let (tv, _) = infer(&fctx, &fenv, fl, m)?;
    terminal_level_v(&tv, fl)
}

fn infer_elim(ctx: &Env, env: &Env, l: usize, t: &Term)
              -> R<(Value, Term)> {
    let (s, m, cases) = match t {
        Term::Elim(s, m, cases) => (s, m, cases),
        _ => unreachable!(),
    };
    let (st, es) = infer(ctx, env, l, s)?;
    let (d, denv, idx) = mu_parts(&st)?;
    let lev = motive_level(ctx, env, l, m, &d, &denv)?;
    let mty = motive_ty(&d, &denv, &denv, 0, &Rc::new(vec![]), lev)?;
    let em = check(ctx, env, l, m, &mty)?;
    let pv = eval(&em, env)?;
    let mut want: Vec<String> =
        d.cons().iter().map(|c| c.tag.clone()).collect();
    let mut got: Vec<String> =
        cases.iter().map(|(k, _)| k.clone()).collect();
    want.sort();
    got.sort();
    if want != got {
        return terr(format!("elim cases {got:?} != constructors {want:?}"));
    }
    let mut ecases = Vec::new();
    for con in d.cons() {
        let ct = case_type(&denv, &d, &pv, &con)?;
        let c = &cases.iter().find(|(k, _)| *k == con.tag).unwrap().1;
        ecases.push((con.tag.clone(), check(ctx, env, l, c, &ct)?));
    }
    let mut args = idx;
    args.push(eval(&es, env)?);
    Ok((vapps(pv, args)?,
        Term::Elim(Rc::new(es), Rc::new(em), Rc::new(ecases))))
}

// ---------------------------------------------------------------------------
// Description length and printing (matches the Python kernel exactly).
// ---------------------------------------------------------------------------

pub fn count_nodes(t: &Term) -> usize {
    match t {
        Term::Var(_) | Term::U(_) => 1,
        Term::Pi(_, a, b) | Term::App(a, b) | Term::Let(_, a, b)
        | Term::The(a, b) => 1 + count_nodes(a) + count_nodes(b),
        Term::Lam(_, b) => 1 + count_nodes(b),
        Term::Con(_, args) | Term::ConStar(_, args, _) =>
            1 + args.iter().map(count_nodes).sum::<usize>(),
        Term::Elim(s, m, cs) =>
            1 + count_nodes(s) + count_nodes(m)
            + cs.iter().map(|(_, c)| count_nodes(c)).sum::<usize>(),
        Term::Mu(d) => {
            let mut n = 1;
            for (_, t) in &d.indices {
                n += 1 + count_nodes(t);
            }
            for con in d.cons.borrow().iter() {
                n += 1;
                for f in &con.fields {
                    n += 1 + match f {
                        Field::Arg(_, t) => count_nodes(t),
                        Field::Rec(_, idxs) =>
                            idxs.iter().map(count_nodes).sum::<usize>(),
                    };
                }
                n += con.res.iter().map(count_nodes).sum::<usize>();
            }
            n
        }
    }
}

pub fn as_nat(t: &Term) -> Option<usize> {
    let mut n = 0;
    let mut cur = t;
    loop {
        match cur {
            Term::Con(tag, args) | Term::ConStar(tag, args, _) => {
                if tag == "zero" && args.is_empty() {
                    return Some(n);
                }
                if tag == "suc" && args.len() == 1 {
                    n += 1;
                    cur = &args[0];
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
}

pub fn to_str(t: &Term) -> String {
    match t {
        Term::Var(x) => x.clone(),
        Term::U(l) => format!("U{l}"),
        Term::Pi(x, a, b) => {
            if term_fvs(b).contains(x) {
                format!("(pi ({x} {}) {})", to_str(a), to_str(b))
            } else {
                format!("(-> {} {})", to_str(a), to_str(b))
            }
        }
        Term::Lam(..) => {
            let mut ps = Vec::new();
            let mut cur = t;
            while let Term::Lam(x, b) = cur {
                ps.push(x.clone());
                cur = b;
            }
            format!("(lam ({}) {})", ps.join(" "), to_str(cur))
        }
        Term::App(..) => {
            let mut sp = Vec::new();
            let mut cur = t;
            while let Term::App(f, a) = cur {
                sp.push(a);
                cur = f;
            }
            let mut parts = vec![to_str(cur)];
            for a in sp.into_iter().rev() {
                parts.push(to_str(a));
            }
            format!("({})", parts.join(" "))
        }
        Term::Let(x, v, b) =>
            format!("(let ({x} {}) {})", to_str(v), to_str(b)),
        Term::The(ty, e) =>
            format!("(the {} {})", to_str(ty), to_str(e)),
        Term::Con(tag, args) | Term::ConStar(tag, args, _) => {
            if let Some(n) = as_nat(t) {
                return n.to_string();
            }
            if args.is_empty() {
                return tag.clone();
            }
            let body: Vec<String> = args.iter().map(to_str).collect();
            format!("({tag} {})", body.join(" "))
        }
        Term::Elim(s, m, cs) => {
            let mut sorted: Vec<&(String, Term)> = cs.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            let body: Vec<String> = sorted.iter()
                .map(|(tg, c)| format!("({tg} => {})", to_str(c)))
                .collect();
            format!("(elim {} {} {})", to_str(s), to_str(m),
                    body.join(" "))
        }
        Term::Mu(d) => {
            let ix: Vec<String> = d.indices.iter()
                .map(|(nm, t)| format!("({nm} {})", to_str(t)))
                .collect();
            let mut cs = Vec::new();
            for con in d.cons.borrow().iter() {
                let mut fs = Vec::new();
                for f in &con.fields {
                    match f {
                        Field::Arg(nm, t) =>
                            fs.push(format!("({nm} {})", to_str(t))),
                        Field::Rec(nm, idxs) => {
                            let ii: Vec<String> =
                                idxs.iter().map(to_str).collect();
                            let ii = ii.join(" ");
                            let sep = if ii.is_empty() { "" } else { " " };
                            fs.push(format!("({nm} rec{sep}{ii})"));
                        }
                    }
                }
                let mut r = String::new();
                for x in &con.res {
                    let _ = write!(r, " {}", to_str(x));
                }
                if fs.is_empty() && r.is_empty() {
                    cs.push(format!("({})", con.tag));
                } else {
                    let arrow = if r.is_empty() {
                        String::new()
                    } else {
                        format!(" ->{r}")
                    };
                    cs.push(format!("({} {}{})", con.tag,
                                    fs.join(" "), arrow));
                }
            }
            let mut hdr = format!("(data {}", d.name);
            if !ix.is_empty() {
                let _ = write!(hdr, " [{}]", ix.join(" "));
            }
            format!("{hdr} {})", cs.join(" "))
        }
    }
}
