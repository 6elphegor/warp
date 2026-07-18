//! Forward mode, ported from generate.py's FTable: a table of
//! (term, type) pairs grown by moves that only combine entries already
//! known well-typed -- application, constructor application, binder
//! discharge from hypothesis sub-tables, elimination -- with every
//! result type read off the construction. Cap rejections are
//! cap-tagged so raise_cap + re-close is lossless; stream-style
//! consumption is the `emitted` cursor over `entries`.

use crate::backward::{eval_arg, is_data, safe_conv};
use crate::kernel::*;
use crate::rng::{weighted, Rng};
use crate::scope::Scope;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub struct FEntry {
    pub t: Term,
    pub et: Term,
    pub tv: Value,
    pub v: Value,
    pub qt: Term,
    pub dl: usize,
    pub nkey: String,
    pub domkey: Option<String>,
}

/// add() verdict: admitted (index), permanently rejected, or rejected
/// only by the DL cap (retryable after raise_cap).
#[derive(PartialEq, Clone, Copy)]
pub enum Verdict {
    Added(usize),
    No,
    Capped,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Move {
    App(usize, usize),
    Bind(usize, usize),
    ConLeaf(usize, String, Vec<usize>),
    ElimHead(usize, usize),
    ElimLeaf(usize, usize, Vec<usize>),
}

pub struct FTable {
    pub sc: Scope,
    pub max_dl: usize,
    pub depth: usize,
    pub entries: Vec<FEntry>,
    pub emitted: usize,
    seen: HashSet<(String, String)>,
    seen_capped: HashSet<(String, String, usize)>,
    tried: HashSet<Move>,
    tried_capped: HashSet<(Move, usize)>,
    by_type: HashMap<String, Vec<usize>>,
    subs: HashMap<usize, Option<(String, Scope, Box<FTable>)>>,
    stale: bool,
}

impl FTable {
    pub fn new(sc: Scope, max_dl: usize, depth: usize) -> FTable {
        let mut t = FTable { sc, max_dl, depth,
                             entries: Vec::new(), emitted: 0,
                             seen: HashSet::new(),
                             seen_capped: HashSet::new(),
                             tried: HashSet::new(),
                             tried_capped: HashSet::new(),
                             by_type: HashMap::new(),
                             subs: HashMap::new(),
                             stale: false };
        t.seed();
        t
    }

    fn seed(&mut self) {
        for (nm, tv) in self.sc.vars.clone() {
            self.add(var(&nm), &tv, None);
        }
        self.add(Term::U(0), &Value::VU(1), None);
    }

    pub fn add(&mut self, t: Term, tv: &Value, qt: Option<Term>)
               -> Verdict {
        let l = self.sc.l();
        let nq = match quote(tv, l, Some(&self.sc.names)) {
            Ok(q) => q,
            Err(_) => return Verdict::No,
        };
        let qt = qt.unwrap_or_else(|| nq.clone());
        let key = (to_str(&t), to_str(&qt));
        if self.seen.contains(&key) {
            return Verdict::No;
        }
        let ckey = (key.0.clone(), key.1.clone(), self.max_dl);
        if self.seen_capped.contains(&ckey) {
            return Verdict::Capped;
        }
        let dl = 1 + count_nodes(&qt) + count_nodes(&t);
        if dl > self.max_dl {
            self.seen_capped.insert(ckey);
            return Verdict::Capped;
        }
        self.seen.insert(key);
        let et = match check(&self.sc.ctx, &self.sc.env, l, &t, tv) {
            Ok(et) => et,
            Err(_) => return Verdict::No,
        };
        let v = match eval(&et, &self.sc.env) {
            Ok(v) => v,
            Err(_) => return Verdict::No,
        };
        let domkey = match tv {
            Value::VPi(_, dom, _) =>
                quote(dom, l, Some(&self.sc.names)).ok()
                    .map(|q| to_str(&q)),
            _ => None,
        };
        let nkey = to_str(&nq);
        let i = self.entries.len();
        self.by_type.entry(nkey.clone()).or_default().push(i);
        self.entries.push(FEntry { t, et, tv: tv.clone(), v, qt, dl,
                                   nkey, domkey });
        Verdict::Added(i)
    }

    pub fn bucket_of(&self, tv: &Value) -> Vec<usize> {
        match quote(tv, self.sc.l(), Some(&self.sc.names)) {
            Ok(q) => self.by_type.get(&to_str(&q)).cloned()
                .unwrap_or_default(),
            Err(_) => vec![],
        }
    }

    fn fresh_move(&self, mk: &Move) -> bool {
        !self.tried.contains(mk)
            && !self.tried_capped.contains(&(mk.clone(), self.max_dl))
    }

    fn mark_move(&mut self, mk: Move, r: Verdict) {
        if r == Verdict::Capped {
            self.tried_capped.insert((mk, self.max_dl));
        } else {
            self.tried.insert(mk);
        }
    }

    // -- moves ------------------------------------------------------------

    pub fn mk_apply(&mut self, fi: usize, ai: usize) -> Verdict {
        let (ft, ftv) = (self.entries[fi].t.clone(),
                         self.entries[fi].tv.clone());
        if matches!(ft, Term::Lam(..)) {
            return Verdict::No; // redex heads don't infer
        }
        let (x, clo) = match &ftv {
            Value::VPi(x, _, clo) => (x.clone(), clo.clone()),
            _ => return Verdict::No,
        };
        let av = self.entries[ai].v.clone();
        let at = self.entries[ai].t.clone();
        let tv = match capply(&x, &clo, av) {
            Ok(v) => v,
            Err(_) => return Verdict::No,
        };
        self.add(Term::App(Rc::new(ft), Rc::new(at)), &tv, None)
    }

    /// One random constructor pair at table type entry ti.
    pub fn mk_con_random(&mut self, ti: usize, rng: &mut Rng)
                         -> Verdict {
        let ev = self.entries[ti].v.clone();
        let et = self.entries[ti].t.clone();
        if !matches!(self.entries[ti].tv, Value::VU(_))
            || !is_data(&ev) {
            return Verdict::No;
        }
        let (d, denv, idx) = match mu_parts(&ev) {
            Ok(p) => p,
            Err(_) => return Verdict::No,
        };
        let cons = d.cons();
        if cons.is_empty() {
            return Verdict::No;
        }
        let selfb = Value::VMu(d.clone(), denv.clone(), Rc::new(vec![]));
        let con = &cons[rng.randrange(cons.len())];
        let mut fe = denv.clone();
        let mut args = Vec::new();
        let mut picks = Vec::new();
        for f in &con.fields {
            let tv = match f {
                Field::Arg(_, ft) => match eval(ft, &fe) {
                    Ok(v) => v,
                    Err(_) => return Verdict::No,
                },
                Field::Rec(_, idxs) => {
                    let mut ivs = Vec::new();
                    for t in idxs {
                        match eval(t, &fe) {
                            Ok(v) => ivs.push(v),
                            Err(_) => return Verdict::No,
                        }
                    }
                    match vapps(selfb.clone(), ivs) {
                        Ok(v) => v,
                        Err(_) => return Verdict::No,
                    }
                }
            };
            let cs = self.bucket_of(&tv);
            if cs.is_empty() {
                return Verdict::No;
            }
            let ci = cs[rng.randrange(cs.len())];
            fe = ext(&fe, f.name(), self.entries[ci].v.clone());
            args.push(self.entries[ci].t.clone());
            picks.push(ci);
        }
        let mk = Move::ConLeaf(ti, con.tag.clone(), picks);
        if !self.fresh_move(&mk) {
            return Verdict::No;
        }
        for (gv, r) in idx.iter().zip(con.res.iter()) {
            match eval(r, &fe) {
                Ok(rv) if safe_conv(&rv, gv, self.sc.l()) => {}
                _ => {
                    self.mark_move(mk, Verdict::No);
                    return Verdict::No;
                }
            }
        }
        let r = self.add(Term::Con(con.tag.clone(), Rc::new(args)),
                         &ev, Some(et));
        self.mark_move(mk, r);
        r
    }

    /// All constructor pairs at type entry ti (enumeration closure).
    pub fn gen_cons(&mut self, ti: usize) {
        let ev = self.entries[ti].v.clone();
        let et = self.entries[ti].t.clone();
        if !matches!(self.entries[ti].tv, Value::VU(_))
            || !is_data(&ev) {
            return;
        }
        let (d, denv, idx) = match mu_parts(&ev) {
            Ok(p) => p,
            Err(_) => return,
        };
        let selfb = Value::VMu(d.clone(), denv.clone(), Rc::new(vec![]));
        for con in d.cons() {
            self.cons_go(ti, &con, &selfb, &denv, &idx, &ev, &et, 0,
                         denv.clone(), Vec::new(), Vec::new());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cons_go(&mut self, ti: usize, con: &ConDecl, selfb: &Value,
               denv: &Env, idx: &[Value], ev: &Value, et: &Term,
               i: usize, fe: Env, args: Vec<Term>,
               picks: Vec<usize>) {
        if i == con.fields.len() {
            let mk = Move::ConLeaf(ti, con.tag.clone(), picks);
            if !self.fresh_move(&mk) {
                return;
            }
            for (gv, r) in idx.iter().zip(con.res.iter()) {
                match eval(r, &fe) {
                    Ok(rv) if safe_conv(&rv, gv, self.sc.l()) => {}
                    _ => {
                        self.mark_move(mk, Verdict::No);
                        return;
                    }
                }
            }
            let r = self.add(
                Term::Con(con.tag.clone(), Rc::new(args)),
                ev, Some(et.clone()));
            self.mark_move(mk, r);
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
        for ci in self.bucket_of(&tv) {
            let cv = self.entries[ci].v.clone();
            let ct = self.entries[ci].t.clone();
            let mut nargs = args.clone();
            nargs.push(ct);
            let mut npicks = picks.clone();
            npicks.push(ci);
            self.cons_go(ti, con, selfb, denv, idx, ev, et, i + 1,
                         ext(&fe, f.name(), cv), nargs, npicks);
        }
    }

    fn sub(&mut self, di: usize, close_it: bool)
           -> Option<(String, Scope)> {
        if let Some(s) = self.subs.get(&di) {
            match s {
                None => return None,
                Some((x, sc2, _)) => {
                    let (x, sc2) = (x.clone(), sc2.clone());
                    if close_it {
                        let sub = self.subs.get_mut(&di).unwrap()
                            .as_mut().unwrap();
                        if sub.2.stale {
                            sub.2.close();
                        }
                    }
                    return Some((x, sc2));
                }
            }
        }
        let dome_t = self.entries[di].t.clone();
        let dome_tv = self.entries[di].tv.clone();
        let dome_v = self.entries[di].v.clone();
        let sub_max = self.max_dl as i64 - 2
            - count_nodes(&dome_t) as i64;
        if self.depth == 0 || !matches!(dome_tv, Value::VU(_))
            || sub_max < 3 {
            self.subs.insert(di, None);
            return None;
        }
        let x = format!("x{}", self.sc.l());
        let (sc2, _) = self.sc.bind(&x, dome_v);
        let mut sub = FTable::new(sc2.clone(), sub_max as usize,
                                  self.depth - 1);
        if close_it {
            sub.close();
        }
        self.subs.insert(di, Some((x.clone(), sc2.clone(),
                                   Box::new(sub))));
        Some((x, sc2))
    }

    pub fn mk_lam(&mut self, di: usize, bi: usize) -> Verdict {
        let (x, sc2, bt, btv) = {
            let s = match self.subs.get(&di) {
                Some(Some((x, sc2, sub))) if bi < sub.entries.len() =>
                    (x.clone(), sc2.clone(),
                     sub.entries[bi].t.clone(),
                     sub.entries[bi].tv.clone()),
                _ => return Verdict::No,
            };
            s
        };
        let dome_t = self.entries[di].t.clone();
        let qb = match quote(&btv, sc2.l(), Some(&sc2.names)) {
            Ok(q) => q,
            Err(_) => return Verdict::No,
        };
        let pit = Term::Pi(x.clone(), Rc::new(dome_t), Rc::new(qb));
        let piv = match eval(&pit, &self.sc.env) {
            Ok(v) => v,
            Err(_) => return Verdict::No,
        };
        self.add(Term::Lam(x, Rc::new(bt)), &piv, Some(pit))
    }

    pub fn mk_pi(&mut self, di: usize, bi: usize) -> Verdict {
        let (x, bt, blev) = match self.subs.get(&di) {
            Some(Some((x, _, sub))) if bi < sub.entries.len() => {
                match sub.entries[bi].tv {
                    Value::VU(u) => (x.clone(),
                                     sub.entries[bi].t.clone(), u),
                    _ => return Verdict::No,
                }
            }
            _ => return Verdict::No,
        };
        let dlev = match self.entries[di].tv {
            Value::VU(u) => u,
            _ => return Verdict::No,
        };
        let dome_t = self.entries[di].t.clone();
        let lev = dlev.max(blev);
        self.add(Term::Pi(x, Rc::new(dome_t), Rc::new(bt)),
                 &Value::VU(lev), Some(Term::U(lev)))
    }

    fn elim_parts(&mut self, si: usize, mi: usize)
                  -> Option<(u32, Vec<(String, Value)>, Value)> {
        let hkey = Move::ElimHead(si, mi);
        if self.tried.contains(&hkey) {
            return None;
        }
        let stv = self.entries[si].tv.clone();
        let st = self.entries[si].t.clone();
        let mtv = self.entries[mi].tv.clone();
        let mv = self.entries[mi].v.clone();
        let bad = |zelf: &mut FTable| {
            zelf.tried.insert(Move::ElimHead(si, mi));
            None
        };
        if !is_data(&stv)
            || matches!(st, Term::Con(..) | Term::ConStar(..)
                        | Term::Lam(..))
            || !matches!(mtv, Value::VPi(..)) {
            return bad(self);
        }
        let glev = match terminal_level(&mtv, self.sc.l()) {
            Some(g) => g,
            None => return bad(self),
        };
        let (d, denv, idx) = match mu_parts(&stv) {
            Ok(p) => p,
            Err(_) => return bad(self),
        };
        let want_mty = match motive_ty(&d, &denv, &denv, 0,
                                       &Rc::new(vec![]), glev) {
            Ok(v) => v,
            Err(_) => return bad(self),
        };
        if !safe_conv(&mtv, &want_mty, self.sc.l()) {
            return bad(self);
        }
        let mut ctypes = Vec::new();
        for con in d.cons() {
            match case_type(&denv, &d, &mv, &con) {
                Ok(ct) => ctypes.push((con.tag.clone(), ct)),
                Err(_) => return bad(self),
            }
        }
        let mut args = idx;
        args.push(self.entries[si].v.clone());
        let rtv = match vapps(mv, args) {
            Ok(v) => v,
            Err(_) => return bad(self),
        };
        Some((glev, ctypes, rtv))
    }

    pub fn gen_elims(&mut self, si: usize, mi: usize) {
        let (glev, ctypes, rtv) = match self.elim_parts(si, mi) {
            Some(p) => p,
            None => return,
        };
        let st = self.entries[si].t.clone();
        let mt = self.entries[mi].t.clone();
        self.elim_go(si, mi, glev, &ctypes, &rtv, &st, &mt, 0,
                     Vec::new(), Vec::new());
    }

    #[allow(clippy::too_many_arguments)]
    fn elim_go(&mut self, si: usize, mi: usize, glev: u32,
               ctypes: &[(String, Value)], rtv: &Value, st: &Term,
               mt: &Term, i: usize, acc: Vec<(String, Term)>,
               picks: Vec<usize>) {
        if i == ctypes.len() {
            let mk = Move::ElimLeaf(si, mi, picks);
            if !self.fresh_move(&mk) {
                return;
            }
            let r = self.add(
                Term::Elim(Rc::new(st.clone()),
                           Rc::new(mt.clone()), Rc::new(acc)),
                rtv, None);
            self.mark_move(mk, r);
            return;
        }
        let (tag, ct) = &ctypes[i];
        for ci in self.bucket_of(ct) {
            let mut nacc = acc.clone();
            nacc.push((tag.clone(), self.entries[ci].t.clone()));
            let mut npicks = picks.clone();
            npicks.push(ci);
            self.elim_go(si, mi, glev, ctypes, rtv, st, mt, i + 1,
                         nacc, npicks);
        }
    }

    pub fn mk_elim_random(&mut self, si: usize, mi: usize,
                          rng: &mut Rng) -> Verdict {
        let (glev, ctypes, rtv) = match self.elim_parts(si, mi) {
            Some(p) => p,
            None => return Verdict::No,
        };
        let st = self.entries[si].t.clone();
        let mt = self.entries[mi].t.clone();
        let mut cases = Vec::new();
        for (tag, ct) in &ctypes {
            let cs = self.bucket_of(ct);
            if cs.is_empty() {
                return Verdict::No;
            }
            let ci = cs[rng.randrange(cs.len())];
            cases.push((tag.clone(), self.entries[ci].t.clone()));
        }
        self.add(Term::Elim(Rc::new(st), Rc::new(mt),
                            Rc::new(cases)),
                 &rtv, None)
    }

    // -- drivers ----------------------------------------------------------

    /// Saturate to a fixpoint under the DL cap.
    pub fn close(&mut self) {
        for _round in 0..64 {
            let n = self.entries.len();
            for fi in 0..n {
                let dk = match &self.entries[fi].domkey {
                    Some(dk) => dk.clone(),
                    None => continue,
                };
                let ais = self.by_type.get(&dk).cloned()
                    .unwrap_or_default();
                for ai in ais {
                    let mk = Move::App(fi, ai);
                    if self.fresh_move(&mk) {
                        let r = self.mk_apply(fi, ai);
                        self.mark_move(mk, r);
                    }
                }
            }
            for ti in 0..n {
                self.gen_cons(ti);
            }
            for di in 0..n {
                if self.sub(di, true).is_some() {
                    let nsub = self.subs.get(&di).unwrap().as_ref()
                        .unwrap().2.entries.len();
                    for bi in 0..nsub {
                        let mk = Move::Bind(di, bi);
                        if self.fresh_move(&mk) {
                            let r1 = self.mk_lam(di, bi);
                            let r2 = self.mk_pi(di, bi);
                            let r = if r1 == Verdict::Capped
                                || r2 == Verdict::Capped {
                                Verdict::Capped
                            } else {
                                r1
                            };
                            self.mark_move(mk, r);
                        }
                    }
                }
            }
            for si in 0..n {
                if !is_data(&self.entries[si].tv) {
                    continue;
                }
                for mi in 0..n {
                    self.gen_elims(si, mi);
                }
            }
            if self.entries.len() == n {
                break;
            }
        }
        self.stale = false;
    }

    /// Entries admitted since the last drain (stream-style cursor).
    pub fn drain(&mut self) -> std::ops::Range<usize> {
        let r = self.emitted..self.entries.len();
        self.emitted = self.entries.len();
        r
    }

    /// Raise the joint-DL cap losslessly: re-seed, clear cap-blocked
    /// sub-table slots, lift live sub-tables' caps.
    pub fn raise_cap(&mut self, max_dl: usize) {
        self.max_dl = max_dl;
        self.stale = true;
        self.seed();
        let blocked: Vec<usize> = self.subs.iter()
            .filter(|(_, s)| s.is_none())
            .map(|(di, _)| *di)
            .collect();
        for di in blocked {
            self.subs.remove(&di);
        }
        let dis: Vec<usize> = self.subs.keys().cloned().collect();
        for di in dis {
            let nd = count_nodes(&self.entries[di].t);
            let sub_max = max_dl as i64 - 2 - nd as i64;
            if sub_max >= 3 {
                if let Some(Some((_, _, sub))) = self.subs.get_mut(&di) {
                    sub.raise_cap(sub_max as usize);
                }
            }
        }
    }

    /// One weighted random move; Some(index) if a new pair landed.
    pub fn random_step(&mut self, rng: &mut Rng) -> Option<usize> {
        let n = self.entries.len();
        let kinds: [(&str, f64); 4] = [("app", 2.0), ("con", 2.0),
                                       ("bind", 1.2), ("elim", 0.6)];
        let kind = *weighted(rng, &kinds);
        let r = match kind {
            "app" => {
                let fs: Vec<usize> = (0..n)
                    .filter(|i| self.entries[*i].domkey.is_some())
                    .collect();
                if fs.is_empty() {
                    return None;
                }
                let fi = *rng.choice(&fs);
                let dk = self.entries[fi].domkey.clone().unwrap();
                let cs = self.by_type.get(&dk).cloned()
                    .unwrap_or_default();
                if cs.is_empty() {
                    return None;
                }
                let ai = *rng.choice(&cs);
                self.mk_apply(fi, ai)
            }
            "con" => {
                let ts: Vec<usize> = (0..n)
                    .filter(|i| matches!(self.entries[*i].tv,
                                         Value::VU(_))
                            && is_data(&self.entries[*i].v))
                    .collect();
                if ts.is_empty() {
                    return None;
                }
                // indexed families are the theorem-bearing minority:
                // visit them often
                let ix: Vec<usize> = ts.iter().cloned()
                    .filter(|i| matches!(&self.entries[*i].v,
                                         Value::VMu(d, _, _)
                                         if !d.indices.is_empty()))
                    .collect();
                let pool = if !ix.is_empty() && rng.random() < 0.5 {
                    &ix
                } else {
                    &ts
                };
                let ti = *rng.choice(pool);
                self.mk_con_random(ti, rng)
            }
            "bind" => {
                let ds: Vec<usize> = (0..n)
                    .filter(|i| matches!(self.entries[*i].tv,
                                         Value::VU(_)))
                    .collect();
                if ds.is_empty() {
                    return None;
                }
                let di = *rng.choice(&ds);
                if self.sub(di, false).is_none() {
                    return None;
                }
                {
                    let sub = &mut self.subs.get_mut(&di).unwrap()
                        .as_mut().unwrap().2;
                    for _ in 0..3 {
                        sub.random_step(rng);
                    }
                }
                let nsub = self.subs.get(&di).unwrap().as_ref()
                    .unwrap().2.entries.len();
                if nsub == 0 {
                    return None;
                }
                let bi = rng.randrange(nsub);
                let is_ty = matches!(
                    self.subs.get(&di).unwrap().as_ref().unwrap()
                        .2.entries[bi].tv,
                    Value::VU(_));
                if is_ty && rng.random() < 0.35 {
                    self.mk_pi(di, bi)
                } else {
                    self.mk_lam(di, bi)
                }
            }
            _ => {
                let ss: Vec<usize> = (0..n)
                    .filter(|i| is_data(&self.entries[*i].tv))
                    .collect();
                let ms: Vec<usize> = (0..n)
                    .filter(|i| matches!(self.entries[*i].tv,
                                         Value::VPi(..)))
                    .collect();
                if ss.is_empty() || ms.is_empty() {
                    return None;
                }
                self.mk_elim_random(*rng.choice(&ss),
                                    *rng.choice(&ms), rng)
            }
        };
        match r {
            Verdict::Added(i) => Some(i),
            _ => None,
        }
    }
}

pub fn terminal_level(tv: &Value, l: usize) -> Option<u32> {
    let mut tv = tv.clone();
    let mut k = l + 4096;
    loop {
        match &tv {
            Value::VPi(x, _, clo) => {
                match capply(x, clo, vvar(k)) {
                    Ok(nv) => tv = nv,
                    Err(_) => return None,
                }
                k += 1;
            }
            Value::VU(u) => return Some(*u),
            _ => return None,
        }
    }
}

pub fn type_head(t: &Term) -> Option<&str> {
    let mut cur = t;
    while let Term::App(f, _) = cur {
        cur = f;
    }
    match cur {
        Term::Var(x) => Some(x),
        _ => None,
    }
}
