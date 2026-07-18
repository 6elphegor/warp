//! Goal-language parser, ported from generate.py's parse_goal/build.
//! The same tiny s-expression surface: (-> A B C), (pi (x A) B),
//! (lam (x ...) e), (let (x v) e), (the T e), (f a b), ints for Nat,
//! (con c e ...), (data Name ((i T) ...) (c field ... [-> idx ...]) ...)
//! where field ::= (x T) | (x rec idx ...). This is the surface the RL
//! phase's model-generated types arrive in.

use crate::kernel::*;
use crate::prelude::nat;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub enum Sexp {
    A(String),
    L(Vec<Sexp>),
}

const CON_SUGAR: [&str; 6] = ["true", "false", "tt", "zero", "refl",
                              "nil"];

pub fn parse_goal(src: &str) -> Result<Term, String> {
    let toks: Vec<String> = src.replace('(', " ( ").replace(')', " ) ")
        .split_whitespace().map(|s| s.to_string()).collect();
    let mut pos = 0usize;
    let x = rd(&toks, &mut pos).ok_or_else(|| format!("bad goal {src:?}"))?;
    if pos != toks.len() {
        return Err(format!("bad goal {src:?}: trailing input"));
    }
    build(&x)
}

fn rd(toks: &[String], pos: &mut usize) -> Option<Sexp> {
    if *pos >= toks.len() {
        return None;
    }
    let t = &toks[*pos];
    *pos += 1;
    if t == "(" {
        let mut xs = Vec::new();
        while *pos < toks.len() && toks[*pos] != ")" {
            xs.push(rd(toks, pos)?);
        }
        *pos += 1;
        return Some(Sexp::L(xs));
    }
    if t == ")" {
        return None;
    }
    Some(Sexp::A(t.clone()))
}

fn atom(x: &Sexp) -> Result<&str, String> {
    match x {
        Sexp::A(s) => Ok(s),
        Sexp::L(_) => Err("expected an atom".into()),
    }
}

pub fn build(x: &Sexp) -> Result<Term, String> {
    let xs = match x {
        Sexp::A(s) => {
            if let Some(rest) = s.strip_prefix('U') {
                if let Ok(l) = rest.parse::<u32>() {
                    return Ok(Term::U(l));
                }
            }
            if let Ok(n) = s.parse::<i64>() {
                return Ok(nat(n.max(0) as usize));
            }
            if CON_SUGAR.contains(&s.as_str()) {
                return Ok(Term::Con(s.clone(), Rc::new(vec![])));
            }
            return Ok(var(s));
        }
        Sexp::L(xs) => xs,
    };
    if xs.is_empty() {
        return Err("empty form".into());
    }
    let head = match &xs[0] {
        Sexp::A(s) => s.as_str(),
        Sexp::L(_) => "",
    };
    match head {
        "->" => {
            let mut ts = Vec::new();
            for t in &xs[1..] {
                ts.push(build(t)?);
            }
            let mut b = ts.pop().ok_or("-> needs a codomain")?;
            for t in ts.into_iter().rev() {
                b = Term::Pi("_".into(), Rc::new(t), Rc::new(b));
            }
            Ok(b)
        }
        "pi" | "let" => {
            let (bind, body) = match (&xs[1], xs.get(2)) {
                (Sexp::L(b), Some(body)) if b.len() == 2 => (b, body),
                _ => return Err(format!("bad {head} form")),
            };
            let nm = atom(&bind[0])?.to_string();
            let a = build(&bind[1])?;
            let b = build(body)?;
            Ok(if head == "pi" {
                Term::Pi(nm, Rc::new(a), Rc::new(b))
            } else {
                Term::Let(nm, Rc::new(a), Rc::new(b))
            })
        }
        "lam" => {
            let ps = match &xs[1] {
                Sexp::L(ps) => ps,
                _ => return Err("bad lam form".into()),
            };
            let mut b = build(xs.get(2).ok_or("lam needs a body")?)?;
            for p in ps.iter().rev() {
                b = Term::Lam(atom(p)?.to_string(), Rc::new(b));
            }
            Ok(b)
        }
        "the" => Ok(Term::The(
            Rc::new(build(xs.get(1).ok_or("the needs a type")?)?),
            Rc::new(build(xs.get(2).ok_or("the needs a term")?)?))),
        // (elim s P (tag => c) ...): the printer's own spelling; the
        // motive's target universe is derived by the kernel.
        "elim" => {
            let s = build(xs.get(1).ok_or("elim needs a scrutinee")?)?;
            let m = build(xs.get(2).ok_or("elim needs a motive")?)?;
            let mut cases = Vec::new();
            for c in &xs[3..] {
                let c = match c {
                    Sexp::L(c) if c.len() == 3
                        && matches!(&c[1], Sexp::A(a) if a == "=>") => c,
                    _ => return Err("bad elim case (want \
                                     (tag => body))".into()),
                };
                cases.push((atom(&c[0])?.to_string(), build(&c[2])?));
            }
            Ok(Term::Elim(Rc::new(s), Rc::new(m), Rc::new(cases)))
        }
        "suc" => Ok(Term::Con(
            "suc".into(),
            Rc::new(vec![build(xs.get(1).ok_or("suc needs an arg")?)?]))),
        "con" => {
            let tag = atom(xs.get(1).ok_or("con needs a tag")?)?;
            let mut args = Vec::new();
            for a in &xs[2..] {
                args.push(build(a)?);
            }
            Ok(Term::Con(tag.to_string(), Rc::new(args)))
        }
        "data" => {
            let name = atom(xs.get(1).ok_or("data needs a name")?)?;
            let mut rest = &xs[2..];
            let mut indices = Vec::new();
            if let Some(Sexp::L(first)) = rest.first() {
                if matches!(first.first(), Some(Sexp::L(_))) {
                    for i in first {
                        let p = match i {
                            Sexp::L(p) if p.len() == 2 => p,
                            _ => return Err("bad index binder".into()),
                        };
                        indices.push((atom(&p[0])?.to_string(),
                                      build(&p[1])?));
                    }
                    rest = &rest[1..];
                }
            }
            let mut cons = Vec::new();
            for c in rest {
                let c = match c {
                    Sexp::L(c) if !c.is_empty() => c,
                    _ => return Err("bad constructor".into()),
                };
                let tag = atom(&c[0])?.to_string();
                let mut fields = Vec::new();
                let mut res = Vec::new();
                let mut arrow = false;
                for f in &c[1..] {
                    if matches!(f, Sexp::A(s) if s == "->") {
                        arrow = true;
                    } else if arrow {
                        res.push(build(f)?);
                    } else {
                        let fl = match f {
                            Sexp::L(fl) if fl.len() >= 2 => fl,
                            _ => return Err("bad field".into()),
                        };
                        let nm = atom(&fl[0])?.to_string();
                        if matches!(&fl[1], Sexp::A(s) if s == "rec") {
                            let mut idxs = Vec::new();
                            for i in &fl[2..] {
                                idxs.push(build(i)?);
                            }
                            fields.push(Field::Rec(nm, idxs));
                        } else {
                            fields.push(Field::Arg(nm, build(&fl[1])?));
                        }
                    }
                }
                cons.push(ConDecl { tag, fields, res });
            }
            Ok(Term::Mu(Desc::new(name.to_string(), indices, cons)))
        }
        _ => {
            let mut t = build(&xs[0])?;
            for a in &xs[1..] {
                t = Term::App(Rc::new(t), Rc::new(build(a)?));
            }
            Ok(t)
        }
    }
}
