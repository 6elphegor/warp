//! warpgen: Warp (type, term) data generator for LLM training.
//!
//!   warpgen batch [--goals G1,G2,...] [--use names] [--n N]
//!       [--seed S] [--respell P] [--forward-weight W]
//!       [--backward-weight W] [--forward-max D] [--theorems]
//!       [--out FILE]
//!     Emit N JSONL records {"type", "term", "dl", "source"} from the
//!     mixed backward/forward stream (stdout or --out).
//!
//!   warpgen check --type "(-> Nat Nat)" --term "(lam (x) x)"
//!       [--use names]
//!     Reward oracle: exit 0 and print "ok" iff the term inhabits the
//!     type. Reads one "TYPE\tTERM" pair per line from stdin with
//!     --stdin (prints ok/fail per line; never exits nonzero per pair).
//!
//!   warpgen enumerate --goal G [--n N] [--max-size S] [--use names]
//!     First N inhabitants of G in DL order, one "TERM\tDL" per line.
//!
//!   warpgen selftest
//!     Kernel + generator self-checks (mirrors the Python tests).

use std::io::{BufRead, Write};
use std::rc::Rc;

mod backward;
mod batch;
mod forward;
mod kernel;
mod parse;
mod prelude;
mod respell;
mod rng;
mod scope;
#[cfg(test)]
mod tests;

use backward::{enumerate_goal, Gen};
use batch::{entropy_reward, oracle, BatchCfg, Mixer};
use kernel::*;
use parse::parse_goal;
use scope::{register_local_data, root_scope};

struct Args {
    flags: Vec<(String, String)>,
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.flags.iter().rev().find(|(n, _)| n == k)
            .map(|(_, v)| v.as_str())
    }
    fn has(&self, k: &str) -> bool {
        self.flags.iter().any(|(n, _)| n == k)
    }
}

fn parse_args(argv: &[String]) -> Args {
    let mut flags = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        if let Some(name) = argv[i].strip_prefix("--") {
            let bare = ["theorems", "stdin"].contains(&name);
            if !bare && i + 1 < argv.len() {
                flags.push((name.to_string(), argv[i + 1].clone()));
                i += 2;
            } else {
                flags.push((name.to_string(), String::new()));
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    Args { flags }
}

fn use_names(a: &Args) -> Vec<String> {
    a.get("use").unwrap_or("add,mul,Nat,Bool")
        .split(',').filter(|s| !s.is_empty())
        .map(|s| s.to_string()).collect()
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().map(|s| s.as_str()).unwrap_or("");
    let a = parse_args(&argv[argv.len().min(1)..]);
    set_fuel(1_000_000_000);
    match cmd {
        "batch" => cmd_batch(&a),
        "check" => cmd_check(&a),
        "enumerate" => cmd_enumerate(&a),
        "selftest" => cmd_selftest(),
        _ => {
            eprintln!("usage: warpgen batch|check|enumerate|selftest \
                       (see src/main.rs header)");
            std::process::exit(2);
        }
    }
}

fn cmd_batch(a: &Args) {
    let p = prelude::prelude();
    let mut cfg = BatchCfg {
        use_names: use_names(a),
        ..BatchCfg::default()
    };
    if let Some(gs) = a.get("goals") {
        cfg.goals = split_goals(gs);
    }
    if let Some(n) = a.get("n") {
        cfg.n = n.parse().expect("--n");
    }
    if let Some(s) = a.get("seed") {
        cfg.seed = s.parse().expect("--seed");
    }
    if let Some(rp) = a.get("respell") {
        cfg.respell_p = rp.parse().expect("--respell");
    }
    if let Some(w) = a.get("forward-weight") {
        cfg.forward_weight = w.parse().expect("--forward-weight");
    }
    if let Some(w) = a.get("backward-weight") {
        cfg.backward_weight = w.parse().expect("--backward-weight");
    }
    if let Some(d) = a.get("forward-max") {
        cfg.forward_max_dl = d.parse().expect("--forward-max");
    }
    cfg.theorems_only = a.has("theorems");
    let n = cfg.n;
    let mut mixer = Mixer::new(&p, cfg).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let mut out: Box<dyn Write> = match a.get("out") {
        Some(path) => Box::new(std::io::BufWriter::new(
            std::fs::File::create(path).expect("--out"))),
        None => Box::new(std::io::BufWriter::new(std::io::stdout())),
    };
    let mut got = 0;
    while got < n {
        match mixer.next() {
            Some(r) => {
                writeln!(out, "{}", r.jsonl()).expect("write");
                got += 1;
            }
            None => break,
        }
    }
    out.flush().expect("flush");
    if got < n {
        eprintln!("({got} records; streams exhausted under caps)");
    }
}

/// Goals separated by ';' (a goal itself may contain commas or spaces).
fn split_goals(s: &str) -> Vec<String> {
    s.split(';').map(|g| g.trim().to_string())
        .filter(|g| !g.is_empty()).collect()
}

fn cmd_check(a: &Args) {
    let p = prelude::prelude();
    let names = use_names(a);
    if a.has("stdin") {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = line.unwrap_or_default();
            let mut it = line.splitn(2, '\t');
            let (ty, tm) = (it.next().unwrap_or(""),
                            it.next().unwrap_or(""));
            match oracle(&p, &names, ty, tm) {
                Ok(()) => println!("ok"),
                Err(e) => println!("fail\t{}", e.replace('\n', " ")),
            }
        }
        return;
    }
    let ty = a.get("type").unwrap_or_else(|| {
        eprintln!("--type required");
        std::process::exit(2);
    });
    let tm = a.get("term").unwrap_or_else(|| {
        eprintln!("--term required");
        std::process::exit(2);
    });
    match oracle(&p, &names, ty, tm) {
        Ok(()) => println!("ok"),
        Err(e) => {
            println!("fail\t{e}");
            std::process::exit(1);
        }
    }
}

fn cmd_enumerate(a: &Args) {
    let p = prelude::prelude();
    let goal_src = a.get("goal").unwrap_or_else(|| {
        eprintln!("--goal required");
        std::process::exit(2);
    });
    let n: usize = a.get("n").unwrap_or("20").parse().expect("--n");
    let max_size: usize =
        a.get("max-size").unwrap_or("11").parse().expect("--max-size");
    let mut sc = root_scope(&p, &use_names(a));
    let gt = parse_goal(goal_src).expect("goal parse");
    let (_, eg) = infer_type(&sc.ctx, &sc.env, 0, &gt)
        .expect("goal typecheck");
    register_local_data(&eg, &mut sc, None);
    let gv = eval(&eg, &sc.env).expect("goal eval");
    let mut g = Gen::new();
    enumerate_goal(&mut g, &sc, &gv, n, max_size, &mut |t, _et, size| {
        println!("{}\t{}", to_str(t), size);
        true
    });
}

fn cmd_selftest() {
    let p = prelude::prelude();
    let mut pass = 0;
    let mut ok = |name: &str, cond: bool| {
        if cond {
            pass += 1;
        } else {
            eprintln!("FAIL {name}");
            std::process::exit(1);
        }
    };

    // computation
    let nat_t = kernel::var("Nat");
    let five = prelude::ap(kernel::var("add"),
                           vec![prelude::nat(2), prelude::nat(3)]);
    let sc = root_scope(&p, &[]);
    let gv = eval(&nat_t, &sc.env).unwrap();
    let et = check(&sc.ctx, &sc.env, 0, &five, &gv).unwrap();
    let v = eval(&et, &sc.env).unwrap();
    ok("add 2 3 = 5",
       to_str(&quote(&v, 0, None).unwrap()) == "5");

    let e12 = check(&sc.ctx, &sc.env, 0,
                    &prelude::ap(kernel::var("mul"),
                                 vec![prelude::nat(3),
                                      prelude::nat(4)]),
                    &gv).unwrap();
    ok("mul 3 4 = 12",
       to_str(&quote(&eval(&e12, &sc.env).unwrap(), 0, None)
              .unwrap()) == "12");

    // definitional equality in types: refl : Id Nat (add 2 2) 4
    let id_goal = parse_goal("(Id Nat (add 2 2) 4)").unwrap();
    let (_, eg) = infer_type(&sc.ctx, &sc.env, 0, &id_goal).unwrap();
    let idv = eval(&eg, &sc.env).unwrap();
    ok("refl : Id Nat (add 2 2) 4",
       check(&sc.ctx, &sc.env, 0,
             &Term::Con("refl".into(), Rc::new(vec![])), &idv).is_ok());
    let bad = parse_goal("(Id Nat 2 3)").unwrap();
    let (_, ebg) = infer_type(&sc.ctx, &sc.env, 0, &bad).unwrap();
    let badv = eval(&ebg, &sc.env).unwrap();
    ok("refl : Id Nat 2 3 rejected",
       check(&sc.ctx, &sc.env, 0,
             &Term::Con("refl".into(), Rc::new(vec![])), &badv)
       .is_err());

    // vec length checking
    let v2 = parse_goal(
        "(con cons 1 7 (con cons 0 8 nil))").unwrap();
    let vg = parse_goal("(Vec Nat 2)").unwrap();
    let (_, evg) = infer_type(&sc.ctx, &sc.env, 0, &vg).unwrap();
    let vgv = eval(&evg, &sc.env).unwrap();
    ok("vec literal checks at its length",
       check(&sc.ctx, &sc.env, 0, &v2, &vgv).is_ok());
    let vg3 = parse_goal("(Vec Nat 3)").unwrap();
    let (_, evg3) = infer_type(&sc.ctx, &sc.env, 0, &vg3).unwrap();
    let vgv3 = eval(&evg3, &sc.env).unwrap();
    ok("vec literal rejected at wrong length",
       check(&sc.ctx, &sc.env, 0, &v2, &vgv3).is_err());

    // append computes
    let app_t = parse_goal(
        "(append Nat 2 1 (con cons 1 7 (con cons 0 8 nil)) \
         (con cons 0 9 nil))").unwrap();
    let ag = parse_goal("(Vec Nat 3)").unwrap();
    let (_, eag) = infer_type(&sc.ctx, &sc.env, 0, &ag).unwrap();
    let agv = eval(&eag, &sc.env).unwrap();
    let eapp = check(&sc.ctx, &sc.env, 0, &app_t, &agv).unwrap();
    ok("append [7,8] [9] = [7,8,9]",
       to_str(&quote(&eval(&eapp, &sc.env).unwrap(), 0, None).unwrap())
       == "(cons 2 7 (cons 1 8 (cons 0 9 nil)))");

    // the: ascription infers, erases, prices
    let the_t = parse_goal("(the Nat 3)").unwrap();
    let (tv, _) = infer(&sc.ctx, &sc.env, 0, &the_t).unwrap();
    ok("the infers", conv(&tv, &gv, 0).unwrap());
    ok("the costs 1 + type + term", count_nodes(&the_t) == 1 + 1 + 4);

    // oracle round trip
    ok("oracle accepts identity",
       oracle(&p, &["Nat".into()], "(-> Nat Nat)",
              "(lam (x) x)").is_ok());
    ok("oracle rejects ill-typed",
       oracle(&p, &["Nat".into()], "(-> Nat Nat)",
              "(lam (x) true)").is_err());
    ok("oracle rejects bad type syntax",
       oracle(&p, &["Nat".into()], "(-> Nat", "0").is_err());
    ok("oracle handles goal-local data",
       oracle(&p, &[], "(let (D (data Dir (north) (south))) (-> D D))",
              "(lam (d) d)").is_ok());

    // entropy reward shape
    ok("entropy reward peaks at half",
       entropy_reward(1, 2) == 1.0 && entropy_reward(0, 4) == 0.0
       && entropy_reward(4, 4) == 0.0
       && entropy_reward(1, 4) < 1.0);

    println!("{pass} selftests passed");
}
