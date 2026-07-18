#!/bin/sh
# Cross-check the Rust generator against the Python reference:
#   1. Rust-generated corpus records must all check in the Python
#      kernel (parse type + term through generate.parse_goal, check).
#   2. Python-generated forward pairs must all check in the Rust
#      kernel (via warpgen check --stdin).
# Run from warpgen/; requires ../generate.py et al. and a release
# build (cargo build --release).
set -e
cd "$(dirname "$0")"
BIN=./target/release/warpgen
[ -x "$BIN" ] || cargo build --release

echo "== Rust corpus -> Python kernel"
$BIN batch --n 120 --seed 7 --respell 0.3 \
    --goals '(-> Nat Nat);U0;(Id Nat (add 2 2) 4)' > /tmp/warp_rs.jsonl
python3 - <<'EOF'
import json
import sys
sys.path.insert(0, '..')
from kernel import check, infer_type, eval_, set_fuel
from generate import parse_goal, root_scope, register_local_data

set_fuel(10 ** 9)
n = 0
for line in open('/tmp/warp_rs.jsonl'):
    r = json.loads(line)
    sc = root_scope(['add', 'mul', 'Nat', 'Bool'])
    _, eg = infer_type(sc.ctx, sc.env, 0, parse_goal(r['type']))
    register_local_data(eg, sc)
    gv = eval_(eg, sc.env)
    tm = parse_goal(r['term'])
    check(sc.ctx, sc.env, 0, tm, gv)   # raises on failure
    n += 1
print(f'   {n} Rust records check in the Python kernel')
EOF

echo "== Python forward pairs -> Rust kernel"
python3 - > /tmp/warp_py.tsv <<'EOF'
import sys
sys.path.insert(0, '..')
from generate import forward_enumerate, root_scope
from kernel import to_str

sc = root_scope(['Nat', 'Bool', 'not'])
for e in forward_enumerate(sc, 11, depth=2):
    print(f'{to_str(e.qT)}\t{to_str(e.t)}')
EOF
TOTAL=$(wc -l < /tmp/warp_py.tsv | tr -d ' ')
OK=$($BIN check --stdin --use Nat,Bool,not < /tmp/warp_py.tsv \
     | grep -c '^ok')
echo "   $OK/$TOTAL Python pairs check in the Rust kernel"
[ "$OK" = "$TOTAL" ] || { echo "CROSSCHECK FAILED"; exit 1; }
echo "crosscheck passed"
