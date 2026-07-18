//! Warp prelude, ported from prelude.py: every definition is a library
//! term over the kernel. Unit, Empty, Bool, Nat, Sig, Id, List, Vec,
//! Fin are data declarations; add, mul, leq, sym, trans, cong, fst,
//! append, exfalso are eliminator programs.

use crate::kernel::*;
use std::rc::Rc;

pub fn v(x: &str) -> Term {
    Term::Var(x.to_string())
}

pub fn ap(f: Term, args: Vec<Term>) -> Term {
    let mut t = f;
    for a in args {
        t = Term::App(Rc::new(t), Rc::new(a));
    }
    t
}

pub fn apv(f: &str, args: Vec<Term>) -> Term {
    ap(v(f), args)
}

pub fn lam(params: &str, body: Term) -> Term {
    let mut t = body;
    for p in params.split_whitespace().rev() {
        t = Term::Lam(p.to_string(), Rc::new(t));
    }
    t
}

pub fn pi(binders: Vec<(&str, Term)>, body: Term) -> Term {
    let mut t = body;
    for (x, ty) in binders.into_iter().rev() {
        t = Term::Pi(x.to_string(), Rc::new(ty), Rc::new(t));
    }
    t
}

pub fn arrow(ts: Vec<Term>) -> Term {
    let mut it = ts.into_iter().rev();
    let mut t = it.next().expect("arrow needs a codomain");
    for a in it {
        t = Term::Pi("_".to_string(), Rc::new(a), Rc::new(t));
    }
    t
}

pub fn u0() -> Term {
    Term::U(0)
}

pub fn nat(n: usize) -> Term {
    let mut t = Term::Con("zero".to_string(), Rc::new(vec![]));
    for _ in 0..n {
        t = Term::Con("suc".to_string(), Rc::new(vec![t]));
    }
    t
}

pub fn con(tag: &str, args: Vec<Term>) -> Term {
    Term::Con(tag.to_string(), Rc::new(args))
}

pub fn elim(scrut: Term, motive: Term, cases: Vec<(&str, Term)>)
            -> Term {
    Term::Elim(Rc::new(scrut), Rc::new(motive),
               Rc::new(cases.into_iter()
                       .map(|(k, c)| (k.to_string(), c)).collect()))
}

pub fn arg(x: &str, t: Term) -> Field {
    Field::Arg(x.to_string(), t)
}

pub fn rec(x: &str, idxs: Vec<Term>) -> Field {
    Field::Rec(x.to_string(), idxs)
}

pub fn condecl(tag: &str, fields: Vec<Field>, res: Vec<Term>) -> ConDecl {
    ConDecl { tag: tag.to_string(), fields, res }
}

pub fn data(name: &str, indices: Vec<(&str, Term)>,
            cons: Vec<ConDecl>) -> Term {
    Term::Mu(Desc::new(
        name.to_string(),
        indices.into_iter().map(|(x, t)| (x.to_string(), t)).collect(),
        cons))
}

pub struct Prelude {
    pub ctx: Env,
    pub env: Env,
    pub defs: Vec<(String, Term, Option<Term>)>,
}

impl Prelude {
    pub fn define(&mut self, name: &str, ty: Term, tm: Term) {
        let (_, ety) = infer_type(&self.ctx, &self.env, 0, &ty)
            .unwrap_or_else(|e| panic!("prelude {name} type: {e:?}"));
        let tv = eval(&ety, &self.env).unwrap();
        let etm = check(&self.ctx, &self.env, 0, &tm, &tv)
            .unwrap_or_else(|e| panic!("prelude {name}: {e:?}"));
        let vv = eval(&etm, &self.env).unwrap();
        self.ctx = ext(&self.ctx, name, tv);
        self.env = ext(&self.env, name, vv);
        self.defs.push((name.to_string(), ety, Some(etm)));
    }

    pub fn postulate(&mut self, name: &str, ty: Term) -> R<()> {
        let (_, ety) = infer_type(&self.ctx, &self.env, 0, &ty)?;
        let tv = eval(&ety, &self.env)?;
        self.ctx = ext(&self.ctx, name, tv);
        self.env = ext(&self.env, name, vfree(name));
        self.defs.push((name.to_string(), ety, None));
        Ok(())
    }
}

pub fn prelude() -> Prelude {
    let mut p = Prelude { ctx: env_new(), env: env_new(),
                          defs: Vec::new() };

    p.define("Unit", u0(),
             data("Unit", vec![], vec![condecl("tt", vec![], vec![])]));
    p.define("Empty", u0(), data("Empty", vec![], vec![]));
    p.define("Bool", u0(),
             data("Bool", vec![],
                  vec![condecl("true", vec![], vec![]),
                       condecl("false", vec![], vec![])]));

    p.define("exfalso",
             pi(vec![("A", u0()), ("e", v("Empty"))], v("A")),
             lam("A e", elim(v("e"), lam("_x", v("A")), vec![])));

    p.define("not", arrow(vec![v("Bool"), v("Bool")]),
             lam("b", elim(v("b"), lam("_x", v("Bool")),
                           vec![("true", con("false", vec![])),
                                ("false", con("true", vec![]))])));

    p.define("Nat", u0(),
             data("Nat", vec![],
                  vec![condecl("zero", vec![], vec![]),
                       condecl("suc", vec![rec("n", vec![])], vec![])]));

    p.define("add", arrow(vec![v("Nat"), v("Nat"), v("Nat")]),
             lam("m n", elim(v("m"), lam("_x", v("Nat")),
                             vec![("zero", v("n")),
                                  ("suc", lam("k ih",
                                              con("suc",
                                                  vec![v("ih")])))])));

    p.define("mul", arrow(vec![v("Nat"), v("Nat"), v("Nat")]),
             lam("m n", elim(v("m"), lam("_x", v("Nat")),
                             vec![("zero", nat(0)),
                                  ("suc", lam("k ih",
                                              apv("add",
                                                  vec![v("n"),
                                                       v("ih")])))])));

    p.define("leq", arrow(vec![v("Nat"), v("Nat"), v("Bool")]),
             lam("m", elim(
                 v("m"), lam("_x", arrow(vec![v("Nat"), v("Bool")])),
                 vec![("zero", lam("n", con("true", vec![]))),
                      ("suc", lam("k ih n", elim(
                          v("n"), lam("_x", v("Bool")),
                          vec![("zero", con("false", vec![])),
                               ("suc", lam("j _ih",
                                           apv("ih",
                                               vec![v("j")])))])))])));

    p.define("Sig",
             pi(vec![("A", u0()), ("B", arrow(vec![v("A"), u0()]))],
                u0()),
             lam("A B", data("Sig", vec![],
                             vec![condecl(
                                 "pair",
                                 vec![arg("a", v("A")),
                                      arg("b", apv("B", vec![v("a")]))],
                                 vec![])])));

    p.define("fst",
             pi(vec![("A", u0()), ("B", arrow(vec![v("A"), u0()])),
                     ("p", apv("Sig", vec![v("A"), v("B")]))],
                v("A")),
             lam("A B p", elim(v("p"), lam("_x", v("A")),
                               vec![("pair", lam("a b", v("a")))])));

    p.define("Id",
             pi(vec![("A", u0()), ("a", v("A"))],
                arrow(vec![v("A"), u0()])),
             lam("A a", data("Id", vec![("b", v("A"))],
                             vec![condecl("refl", vec![],
                                          vec![v("a")])])));

    p.define("sym",
             pi(vec![("A", u0()), ("a", v("A")), ("b", v("A")),
                     ("p", apv("Id", vec![v("A"), v("a"), v("b")]))],
                apv("Id", vec![v("A"), v("b"), v("a")])),
             lam("A a b p",
                 elim(v("p"),
                      lam("b2 _q", apv("Id", vec![v("A"), v("b2"),
                                                  v("a")])),
                      vec![("refl", con("refl", vec![]))])));

    p.define("trans",
             pi(vec![("A", u0()), ("a", v("A")), ("b", v("A")),
                     ("c", v("A")),
                     ("p", apv("Id", vec![v("A"), v("a"), v("b")])),
                     ("q", apv("Id", vec![v("A"), v("b"), v("c")]))],
                apv("Id", vec![v("A"), v("a"), v("c")])),
             lam("A a b c p q",
                 elim(v("q"),
                      lam("c2 _r", apv("Id", vec![v("A"), v("a"),
                                                  v("c2")])),
                      vec![("refl", v("p"))])));

    p.define("cong",
             pi(vec![("A", u0()), ("B", u0()),
                     ("f", arrow(vec![v("A"), v("B")])),
                     ("a", v("A")), ("b", v("A")),
                     ("p", apv("Id", vec![v("A"), v("a"), v("b")]))],
                apv("Id", vec![v("B"), apv("f", vec![v("a")]),
                               apv("f", vec![v("b")])])),
             lam("A B f a b p",
                 elim(v("p"),
                      lam("b2 _q",
                          apv("Id", vec![v("B"), apv("f", vec![v("a")]),
                                         apv("f", vec![v("b2")])])),
                      vec![("refl", con("refl", vec![]))])));

    p.define("List", arrow(vec![u0(), u0()]),
             lam("A", data("List", vec![],
                           vec![condecl("nil", vec![], vec![]),
                                condecl("cons",
                                        vec![arg("x", v("A")),
                                             rec("xs", vec![])],
                                        vec![])])));

    p.define("Vec", arrow(vec![u0(), v("Nat"), u0()]),
             lam("A", data("Vec", vec![("n", v("Nat"))],
                           vec![condecl("nil", vec![], vec![nat(0)]),
                                condecl(
                                    "cons",
                                    vec![arg("m", v("Nat")),
                                         arg("x", v("A")),
                                         rec("xs", vec![v("m")])],
                                    vec![con("suc",
                                             vec![v("m")])])])));

    p.define("Fin", arrow(vec![v("Nat"), u0()]),
             data("Fin", vec![("n", v("Nat"))],
                  vec![condecl("fz", vec![arg("m", v("Nat"))],
                               vec![con("suc", vec![v("m")])]),
                       condecl("fs",
                               vec![arg("m", v("Nat")),
                                    rec("i", vec![v("m")])],
                               vec![con("suc", vec![v("m")])])]));

    p.define("append",
             pi(vec![("A", u0()), ("m", v("Nat")), ("n", v("Nat")),
                     ("xs", apv("Vec", vec![v("A"), v("m")])),
                     ("ys", apv("Vec", vec![v("A"), v("n")]))],
                apv("Vec", vec![v("A"),
                                apv("add", vec![v("m"), v("n")])])),
             lam("A m n xs ys",
                 elim(v("xs"),
                      lam("m2 _v",
                          apv("Vec", vec![v("A"),
                                          apv("add", vec![v("m2"),
                                                          v("n")])])),
                      vec![("nil", v("ys")),
                           ("cons", lam("m2 x xs2 ih",
                                        con("cons",
                                            vec![apv("add",
                                                     vec![v("m2"),
                                                          v("n")]),
                                                 v("x"),
                                                 v("ih")])))])));

    // Register named datatypes so readback prints them by name.
    for (name, _, etm) in &p.defs {
        let (mut t, mut params) = (etm.as_ref(), Vec::new());
        while let Some(Term::Lam(x, b)) = t {
            params.push(x.clone());
            t = Some(&**b);
        }
        if let Some(Term::Mu(d)) = t {
            register_data(d, name, params);
        }
    }
    p
}
