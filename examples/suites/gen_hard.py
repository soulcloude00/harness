#!/usr/bin/env python3
"""Generate examples/suites/hard.jsonl: tasks that stress the harness, not just the model.

Every task carries a reference solution. Run this script to regenerate the suite and verify
that each check FAILS on the starting files and PASSES once the reference solution is applied,
so every task is both non-trivial and solvable.

    python3 examples/suites/gen_hard.py            # write hard.jsonl and verify
"""
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = []

# The checker starts from the original tree and imports only these solution files.
# Keep tests, benchmark drivers, sales data, and search fixtures outside this list.
OUTPUTS = {
    "data-aggregation": ["summary.json"],
    "find-the-constant": ["ANSWER.txt"],
}


def editable_files(task_id, files):
    if task_id in OUTPUTS:
        return OUTPUTS[task_id]
    return sorted(p for p in files if p.endswith((".py", ".json"))
                  and not os.path.basename(p).startswith(("test_", "check_", "bench.")))


def task(id, split, prompt, files, check, solution):
    TASKS.append(
        {"id": id, "split": split, "prompt": prompt, "files": files, "check": check,
         "editable_files": editable_files(id, files), "_solution": solution}
    )


UNITTEST = "python3 -m unittest discover -q 2>&1 | tail -3 | grep -q '^OK'"

# 1. One failing test buried in thousands of lines of log noise.
noise = "\n".join(
    f"    log.info('sync batch {i}: {i * 7 % 997} records, checksum {i * 31337 % 65521:05x}')"
    for i in range(1, 60)
)
task(
    "buried-failure", "search",
    "The test suite fails somewhere in a lot of log output. Run `python3 -m unittest discover` "
    "and fix the bug in the code (not the tests).",
    {
        "inventory.py": (
            "import logging\n\nlog = logging.getLogger('inventory')\n\n\n"
            "def restock(level, target, pack=12):\n"
            "    \"\"\"Packs needed to bring `level` up to at least `target`.\"\"\"\n"
            "    missing = max(0, target - level)\n"
            "    return missing // pack\n\n\n"
            "def value(items):\n    return sum(price * qty for price, qty in items)\n"
        ),
        "test_inventory.py": (
            "import logging\nimport sys\nimport unittest\n\nfrom inventory import restock, value\n\n"
            "logging.basicConfig(stream=sys.stderr, level=logging.INFO)\n"
            "log = logging.getLogger('sync')\n\n\n"
            "class Noisy(unittest.TestCase):\n"
            + "".join(
                f"    def test_sync_{n:02d}(self):\n        for i in range(1, 60):\n"
                f"            log.info('sync batch %d/{n}: %d records', i, i * 7 % 997)\n"
                f"        self.assertEqual(value([(2, {n})]), {2 * n})\n\n"
                for n in range(1, 61)
            )
            + "\n\nclass Restock(unittest.TestCase):\n"
            "    def test_exact(self):\n        self.assertEqual(restock(0, 24), 2)\n\n"
            "    def test_partial_pack(self):\n        self.assertEqual(restock(10, 25), 2)\n\n"
            "    def test_full(self):\n        self.assertEqual(restock(30, 25), 0)\n"
        ),
    },
    UNITTEST,
    {"inventory.py": None, "_replace": ["inventory.py", "return missing // pack",
                                        "return -(-missing // pack)"]},
)

# 2. Symptom in one module, cause in another.
task(
    "cross-module-bug", "search",
    "test_cart.py fails: totals are wrong. Find the root cause in the shop package and fix it.",
    {
        "shop/__init__.py": "",
        "shop/pricing.py": "def unit_price(sku, catalog):\n    return catalog[sku]\n",
        "shop/discount.py": (
            "RATES = {'SAVE10': 10, 'SAVE25': 25}\n\n\n"
            "def apply(amount, code):\n"
            "    \"\"\"Apply a percentage discount code.\"\"\"\n"
            "    rate = RATES.get(code, 0)\n"
            "    return round(amount * (1 - rate), 2)\n"
        ),
        "shop/tax.py": "def with_tax(amount, rate=0.08):\n    return round(amount * (1 + rate), 2)\n",
        "shop/cart.py": (
            "from shop.discount import apply\nfrom shop.pricing import unit_price\n"
            "from shop.tax import with_tax\n\n\n"
            "def total(lines, catalog, code=None):\n"
            "    subtotal = sum(unit_price(sku, catalog) * qty for sku, qty in lines)\n"
            "    if code:\n        subtotal = apply(subtotal, code)\n"
            "    return with_tax(subtotal)\n"
        ),
        "test_cart.py": (
            "import unittest\n\nfrom shop.cart import total\n\nCATALOG = {'a': 10.0, 'b': 5.0}\n\n\n"
            "class Cart(unittest.TestCase):\n"
            "    def test_plain(self):\n        self.assertEqual(total([('a', 2)], CATALOG), 21.6)\n\n"
            "    def test_save10(self):\n"
            "        self.assertEqual(total([('a', 2), ('b', 2)], CATALOG, 'SAVE10'), 29.16)\n\n"
            "    def test_save25(self):\n"
            "        self.assertEqual(total([('a', 4)], CATALOG, 'SAVE25'), 32.4)\n"
        ),
    },
    UNITTEST,
    {"_replace": ["shop/discount.py", "amount * (1 - rate)", "amount * (1 - rate / 100)"]},
)

# 3. Surgical edit in a long file of near-identical functions.
handlers = []
for n in range(1, 31):
    status = 500 if n == 17 else 200
    handlers.append(
        f"def handler_{n}(request):\n"
        f"    \"\"\"Handle route /r{n}.\"\"\"\n"
        f"    if request.get('route') != '/r{n}':\n"
        f"        return {{'status': 404}}\n"
        + "".join(f"    # validation step {k} for route {n}\n" for k in range(1, 40))
        + f"    payload = {{'route': '/r{n}', 'ok': True}}\n"
        f"    return {{'status': {status}, 'body': payload}}\n\n\n"
    )
legacy = "".join(handlers)
task(
    "surgical-edit", "search",
    "In legacy.py, handler_17 returns status 500 for valid requests; it should return 200 like "
    "the others. Fix only handler_17 and leave every other function byte-for-byte unchanged.",
    {
        "legacy.py": legacy,
        "check_legacy.py": (
            "import hashlib, inspect, legacy\n"
            "for n in range(1, 31):\n"
            "    f = getattr(legacy, f'handler_{n}')\n"
            "    r = f({'route': f'/r{n}'})\n"
            "    assert r['status'] == 200, (n, r)\n"
            "    assert f({'route': '/nope'})['status'] == 404\n"
            "src = inspect.getsource(legacy)\n"
            "assert src.count('def handler_') == 30\n"
            "assert src.count('# validation step') == 30 * 39\n"
            "print('ok')\n"
        ),
    },
    "python3 check_legacy.py",
    {"_replace_nth": ["legacy.py", "'status': 500", "'status': 200"]},
)

# 4. Implement a small CLI against a spec and tests.
task(
    "implement-cli", "search",
    "Implement todo.py as described in SPEC.md so that python3 -m unittest passes.",
    {
        "SPEC.md": (
            "# todo.py\n\nA command-line todo list stored in `todos.json` in the current directory.\n\n"
            "- `python3 todo.py add <text...>` adds an item and prints `added <id>` (ids start at 1).\n"
            "- `python3 todo.py list` prints one line per item: `<id> [ ] <text>` or `<id> [x] <text>`.\n"
            "- `python3 todo.py done <id>` marks it done and prints `done <id>`; an unknown id prints\n"
            "  `no such item <id>` to stderr and exits with status 1.\n"
            "- With no items, `list` prints nothing.\n"
        ),
        "todo.py": "# implement me\n",
        "test_todo.py": (
            "import os, subprocess, sys, tempfile, unittest\n\n"
            "HERE = os.path.dirname(os.path.abspath(__file__))\n\n\n"
            "def run(*args, cwd):\n"
            "    return subprocess.run([sys.executable, os.path.join(HERE, 'todo.py'), *args],\n"
            "                          cwd=cwd, capture_output=True, text=True)\n\n\n"
            "class Todo(unittest.TestCase):\n"
            "    def test_flow(self):\n"
            "        with tempfile.TemporaryDirectory() as d:\n"
            "            self.assertEqual(run('list', cwd=d).stdout, '')\n"
            "            self.assertEqual(run('add', 'buy', 'milk', cwd=d).stdout.strip(), 'added 1')\n"
            "            self.assertEqual(run('add', 'walk', cwd=d).stdout.strip(), 'added 2')\n"
            "            self.assertEqual(run('done', '2', cwd=d).stdout.strip(), 'done 2')\n"
            "            self.assertEqual(run('list', cwd=d).stdout, '1 [ ] buy milk\\n2 [x] walk\\n')\n"
            "            bad = run('done', '9', cwd=d)\n"
            "            self.assertEqual(bad.returncode, 1)\n"
            "            self.assertIn('no such item 9', bad.stderr)\n"
        ),
    },
    UNITTEST,
    {"todo.py": (
        "import json, os, sys\n\nPATH = 'todos.json'\n\n\n"
        "def load():\n    return json.load(open(PATH)) if os.path.exists(PATH) else []\n\n\n"
        "def save(items):\n    json.dump(items, open(PATH, 'w'))\n\n\n"
        "def main(argv):\n    items = load()\n    cmd = argv[0]\n"
        "    if cmd == 'add':\n"
        "        item = {'id': len(items) + 1, 'text': ' '.join(argv[1:]), 'done': False}\n"
        "        items.append(item); save(items); print(f\"added {item['id']}\")\n"
        "    elif cmd == 'list':\n"
        "        for i in items:\n            print(f\"{i['id']} [{'x' if i['done'] else ' '}] {i['text']}\")\n"
        "    elif cmd == 'done':\n"
        "        n = int(argv[1])\n"
        "        for i in items:\n"
        "            if i['id'] == n:\n                i['done'] = True; save(items); print(f'done {n}'); return 0\n"
        "        print(f'no such item {n}', file=sys.stderr); return 1\n    return 0\n\n\n"
        "sys.exit(main(sys.argv[1:]))\n"
    )},
)

# 5. Crash in one module, root cause in another; output must match exactly.
task(
    "stacktrace-root-cause", "search",
    "python3 report.py crashes. Fix the root cause so it prints the report; do not catch or hide "
    "the exception.",
    {
        "loader.py": (
            "RAW = [{'Name': 'Ada', 'Dept': 'Eng', 'Salary': '120'},\n"
            "       {'Name': 'Lin', 'Dept': 'Ops', 'Salary': '95'}]\n\n\n"
            "def records():\n"
            "    \"\"\"Rows with snake_case keys and numeric salaries.\"\"\"\n"
            "    return [{k.upper(): v for k, v in row.items()} for row in RAW]\n"
        ),
        "formatters.py": (
            "def line(row):\n"
            "    return f\"{row['name']:<5}{row['dept']:<5}{int(row['salary']):>5}\"\n"
        ),
        "report.py": (
            "from formatters import line\nfrom loader import records\n\n"
            "for row in records():\n    print(line(row))\n"
        ),
    },
    "test \"$(python3 report.py)\" = \"$(printf 'Ada  Eng    120\\nLin  Ops     95')\" && "
    "! grep -q 'except' report.py formatters.py loader.py",
    {"_replace": ["loader.py", "k.upper()", "k.lower()"]},
)

# 6. Exact aggregation over a CSV: must compute, not guess.
rng = random.Random(7)
regions = ["north", "south", "east", "west"]
products = ["anvil", "bolt", "cog", "drill", "epoxy"]
rows = ["region,product,units,unit_price"]
for _ in range(600):
    rows.append(
        f"{rng.choice(regions)},{rng.choice(products)},{rng.randint(1, 40)},"
        f"{rng.randint(100, 9999) / 100:.2f}"
    )
task(
    "data-aggregation", "search",
    "From sales.csv write summary.json with two keys: `revenue_by_region` (region -> total of "
    "units * unit_price, rounded to 2 decimals) and `top_product` (the product with the most "
    "units sold in total).",
    {"sales.csv": "\n".join(rows) + "\n"},
    "python3 -c \"\nimport csv, json\nrev, units = {}, {}\n"
    "for r in csv.DictReader(open('sales.csv')):\n"
    "    rev[r['region']] = rev.get(r['region'], 0) + int(r['units']) * float(r['unit_price'])\n"
    "    units[r['product']] = units.get(r['product'], 0) + int(r['units'])\n"
    "s = json.load(open('summary.json'))\n"
    "assert {k: round(v, 2) for k, v in rev.items()} == {k: round(v, 2) for k, v in s['revenue_by_region'].items()}, s\n"
    "assert s['top_product'] == max(units, key=units.get), s\n\"",
    {"_script": (
        "import csv, json\nrev, units = {}, {}\n"
        "for r in csv.DictReader(open('sales.csv')):\n"
        "    rev[r['region']] = rev.get(r['region'], 0) + int(r['units']) * float(r['unit_price'])\n"
        "    units[r['product']] = units.get(r['product'], 0) + int(r['units'])\n"
        "json.dump({'revenue_by_region': {k: round(v, 2) for k, v in rev.items()},\n"
        "           'top_product': max(units, key=units.get)}, open('summary.json', 'w'))\n"
    )},
)

# 7. Rename a class across many files.
files = {"accounts/__init__.py": "from accounts.model import UserAccount\n",
         "accounts/model.py": (
             "class UserAccount:\n    def __init__(self, name, balance=0):\n"
             "        self.name = name\n        self.balance = balance\n")}
for n, op in enumerate(["deposit", "withdraw", "freeze", "audit", "export"], 1):
    files[f"accounts/{op}.py"] = (
        f"from accounts.model import UserAccount\n\n\n"
        f"def {op}(account: UserAccount, amount=0) -> UserAccount:\n"
        f"    assert isinstance(account, UserAccount)\n"
        + ("    account.balance += amount\n" if op == "deposit" else "")
        + ("    account.balance -= amount\n" if op == "withdraw" else "")
        + "    return account\n"
    )
files["test_accounts.py"] = (
    "import unittest\n\nfrom accounts import Account\nfrom accounts.deposit import deposit\n"
    "from accounts.withdraw import withdraw\n\n\n"
    "class T(unittest.TestCase):\n    def test_flow(self):\n"
    "        a = withdraw(deposit(Account('x'), 10), 3)\n        self.assertEqual(a.balance, 7)\n"
)
task(
    "rename-refactor", "test",
    "Rename the class UserAccount to Account everywhere in the accounts package (the tests already "
    "use the new name). No references to UserAccount may remain.",
    files,
    UNITTEST + " && ! grep -rq UserAccount --include=*.py .",
    {"_sed": ["UserAccount", "Account"]},
)

# 8. Find the one file among 60 that holds a value.
rng = random.Random(11)
consts = {}
values = rng.sample(range(1000, 9000), 60)
target = 42
values[target] = 7331
for i, v in enumerate(values):
    consts[f"services/svc_{i:02d}/settings.py"] = (
        f"NAME = 'svc_{i:02d}'\nRETRIES = {i % 5}\nTIMEOUT_MS = {v}\n"
    )
task(
    "find-the-constant", "test",
    "Exactly one service under services/ has TIMEOUT_MS = 7331. Write the relative path of its "
    "settings.py (e.g. services/svc_00/settings.py) to ANSWER.txt.",
    consts,
    "test \"$(tr -d '[:space:]' < ANSWER.txt)\" = services/svc_42/settings.py",
    {"_write": ["ANSWER.txt", "services/svc_42/settings.py\n"]},
)

# 9. Fix a parser bug without breaking existing behaviour.
task(
    "regression-safe-fix", "test",
    "parse_duration('1h30m') returns the wrong value. Fix durations.py so every test in "
    "test_durations.py passes.",
    {
        "durations.py": (
            "import re\n\nUNITS = {'h': 3600, 'm': 60, 's': 1}\n\n\n"
            "def parse_duration(text):\n"
            "    \"\"\"'1h30m' -> 5400 seconds. Bare numbers are seconds.\"\"\"\n"
            "    text = text.strip().lower()\n"
            "    if text.isdigit():\n        return int(text)\n"
            "    match = re.match(r'(\\d+)([hms])', text)\n"
            "    if not match:\n        raise ValueError(text)\n"
            "    return int(match.group(1)) * UNITS[match.group(2)]\n"
        ),
        "test_durations.py": (
            "import unittest\n\nfrom durations import parse_duration as p\n\n\n"
            "class D(unittest.TestCase):\n"
            + "".join(
                f"    def test_{i}(self):\n        self.assertEqual(p({inp!r}), {out})\n\n"
                for i, (inp, out) in enumerate([
                    ("90", 90), ("1h", 3600), ("2m", 120), ("45s", 45), (" 3H ", 10800),
                    ("1h30m", 5400), ("2h5m10s", 7510), ("10m5s", 605), ("0s", 0),
                    ("1m60s", 120), ("12h", 43200), ("7", 7)])
            )
            + "    def test_bad(self):\n        with self.assertRaises(ValueError):\n"
            "            p('abc')\n\n    def test_bad_tail(self):\n"
            "        with self.assertRaises(ValueError):\n            p('1h30x')\n"
        ),
    },
    UNITTEST,
    {"_replace": ["durations.py",
                  "    match = re.match(r'(\\d+)([hms])', text)\n    if not match:\n        raise ValueError(text)\n    return int(match.group(1)) * UNITS[match.group(2)]\n",
                  "    if not re.fullmatch(r'(\\d+[hms])+', text):\n        raise ValueError(text)\n    return sum(int(n) * UNITS[u] for n, u in re.findall(r'(\\d+)([hms])', text))\n"]},
)

# 10. Migrate configs to a new schema exactly.
v1 = {
    "api.json": {"version": 1, "host": "0.0.0.0", "port": 80, "debug": False,
                 "db_host": "db", "db_port": 5432, "tags": ["a"]},
    "worker.json": {"version": 1, "host": "127.0.0.1", "port": 9000, "debug": True,
                    "db_host": "db2", "db_port": 6543, "tags": []},
    "cron.json": {"version": 1, "host": "localhost", "port": 0, "debug": False,
                  "db_host": "db", "db_port": 5432, "tags": ["x", "y"]},
}


def to_v2(c):
    return {"version": 2, "server": {"host": c["host"], "port": c["port"]},
            "database": {"host": c["db_host"], "port": c["db_port"]},
            "debug": c["debug"], "tags": c["tags"]}


task(
    "json-migration", "test",
    "Migrate every config in configs/ from version 1 to version 2 as described in MIGRATION.md.",
    {**{f"configs/{k}": json.dumps(v, indent=2) + "\n" for k, v in v1.items()},
     "MIGRATION.md": (
         "# v1 -> v2\n\n- `version` becomes 2.\n- `host` and `port` move into `server` as `host`/`port`.\n"
         "- `db_host` and `db_port` move into `database` as `host`/`port`.\n"
         "- `debug` and `tags` stay at the top level. No other keys.\n")},
    "python3 -c \"\nimport json\nexp = " + json.dumps({k: to_v2(v) for k, v in v1.items()}).replace('"', "'").replace("false", "False").replace("true", "True")
    + "\nfor k, v in exp.items():\n    got = json.load(open('configs/' + k))\n    assert got == v, (k, got)\n\"",
    {"_json": {f"configs/{k}": to_v2(v) for k, v in v1.items()}},
)


# 11. Algorithmic rewrite under a time limit.
task(
    "perf-rewrite", "search",
    "pairs.py is correct but far too slow: python3 bench.py must finish in under 2 seconds. Make "
    "count_pairs fast without changing its results.",
    {
        "pairs.py": (
            "def count_pairs(values, target):\n"
            "    \"\"\"Number of index pairs i < j with values[i] + values[j] == target.\"\"\"\n"
            "    count = 0\n"
            "    for i in range(len(values)):\n"
            "        for j in range(i + 1, len(values)):\n"
            "            if values[i] + values[j] == target:\n"
            "                count += 1\n"
            "    return count\n"
        ),
        "bench.py": (
            "import random, signal, time\nfrom pairs import count_pairs\n\n"
            "signal.alarm(10)  # a hard limit, so a slow version fails fast instead of hanging\n"
            "assert count_pairs([1, 2, 3, 4, 3], 6) == 2\n"
            "assert count_pairs([5, 5, 5], 10) == 3\nassert count_pairs([], 1) == 0\n"
            "assert count_pairs([0, 0, 0, 0], 0) == 6\nassert count_pairs([-1, 1, 2, -2], 0) == 2\n"
            "rng = random.Random(3)\nvalues = [rng.randint(-1000, 1000) for _ in range(200_000)]\n"
            "start = time.time()\nresult = count_pairs(values, 17)\nelapsed = time.time() - start\n"
            "assert result == 9898389, result\n"
            "assert elapsed < 2, f'too slow: {elapsed:.1f}s'\nprint('ok', round(elapsed, 3))\n"
        ),
    },
    "python3 bench.py",
    {"pairs.py": (
        "from collections import Counter\n\n\n"
        "def count_pairs(values, target):\n"
        "    \"\"\"Number of index pairs i < j with values[i] + values[j] == target.\"\"\"\n"
        "    seen = Counter()\n    count = 0\n"
        "    for v in values:\n        count += seen[target - v]\n        seen[v] += 1\n"
        "    return count\n"
    )},
)

# 12. A real parser against a precise spec.
cases = [
    ("1 + 2 * 3", 7), ("(1 + 2) * 3", 9), ("2 ^ 3 ^ 2", 512), ("-2 ^ 2", -4), ("10 / 4", 2.5),
    ("7 - 3 - 2", 2), ("2 * -3", -6), ("((4))", 4), ("1.5 * 2", 3.0), ("  8   -  -2 ", 10),
    ("100 / 10 / 5", 2.0), ("-(3 + 4) * 2", -14), ("2 ^ -1", 0.5), ("0 * (1 + 2)", 0),
]
errors = [("1 +", 3), ("(1 + 2", 6), ("1 + * 2", 4), ("2 $ 3", 2), ("", 0), ("4 / 0", 2)]
task(
    "expression-parser", "test",
    "Implement evaluate(text) in calc.py following SPEC.md so that python3 -m unittest passes.",
    {
        "SPEC.md": (
            "# calc.evaluate(text)\n\n"
            "- Numbers: integers or decimals. Operators: `+ - * / ^` and parentheses.\n"
            "- Precedence: `^` highest and right-associative; then unary minus; then `* /`; then "
            "`+ -`, both left-associative. So `-2 ^ 2` is -4 and `2 ^ -1` is 0.5.\n"
            "- `/` is true division. Results that are whole numbers may be int or float.\n"
            "- On any error raise `CalcError(position)` where `position` is the 0-based index of "
            "the offending character (or `len(text)` for unexpected end of input). Division by "
            "zero reports the position of the `/`.\n"
        ),
        "calc.py": "class CalcError(Exception):\n    def __init__(self, position):\n"
                   "        super().__init__(position)\n        self.position = position\n\n\n"
                   "def evaluate(text):\n    raise NotImplementedError\n",
        "test_calc.py": (
            "import unittest\n\nfrom calc import CalcError, evaluate\n\n\n"
            "class Calc(unittest.TestCase):\n"
            + "".join(f"    def test_ok_{i}(self):\n        self.assertAlmostEqual(evaluate({t!r}), {v})\n\n"
                      for i, (t, v) in enumerate(cases))
            + "".join(f"    def test_err_{i}(self):\n        with self.assertRaises(CalcError) as e:\n"
                      f"            evaluate({t!r})\n        self.assertEqual(e.exception.position, {pos})\n\n"
                      for i, (t, pos) in enumerate(errors))
        ),
    },
    UNITTEST,
    {"calc.py": r"""class CalcError(Exception):
    def __init__(self, position):
        super().__init__(position)
        self.position = position


def evaluate(text):
    tokens = []
    i = 0
    while i < len(text):
        c = text[i]
        if c.isspace():
            i += 1
        elif c.isdigit() or c == '.':
            j = i
            while j < len(text) and (text[j].isdigit() or text[j] == '.'):
                j += 1
            tokens.append(('num', float(text[i:j]) if '.' in text[i:j] else int(text[i:j]), i))
            i = j
        elif c in '+-*/^()':
            tokens.append((c, None, i))
            i += 1
        else:
            raise CalcError(i)
    tokens.append(('end', None, len(text)))
    pos = [0]

    def peek():
        return tokens[pos[0]]

    def take():
        t = tokens[pos[0]]
        pos[0] += 1
        return t

    def expr():
        v = term()
        while peek()[0] in '+-':
            op = take()[0]
            r = term()
            v = v + r if op == '+' else v - r
        return v

    def term():
        v = unary()
        while peek()[0] in '*/':
            op, _, at = take()
            r = unary()
            if op == '/':
                if r == 0:
                    raise CalcError(at)
                v = v / r
            else:
                v = v * r
        return v

    def unary():
        if peek()[0] == '-':
            take()
            return -unary()
        return power()

    def power():
        b = atom()
        if peek()[0] == '^':
            take()
            return b ** unary()
        return b

    def atom():
        kind, value, at = take()
        if kind == 'num':
            return value
        if kind == '(':
            v = expr()
            if peek()[0] != ')':
                raise CalcError(peek()[2])
            take()
            return v
        raise CalcError(at)

    v = expr()
    if peek()[0] != 'end':
        raise CalcError(peek()[2])
    return v
"""},
)

# 13. Stateful component with edge cases.
task(
    "lru-ttl-cache", "test",
    "Implement the Cache class in cache.py as described in its docstrings so that python3 -m "
    "unittest passes.",
    {
        "cache.py": (
            "class Cache:\n"
            "    \"\"\"LRU cache with per-entry time-to-live.\n\n"
            "    Cache(capacity, clock) where clock() returns the current time in seconds.\n"
            "    - put(key, value, ttl=None): insert or replace; ttl in seconds, None = forever.\n"
            "      Replacing a key makes it most recently used. When full, evict the least\n"
            "      recently used live entry; expired entries are dropped before evicting.\n"
            "    - get(key, default=None): value if present and not expired (expiry when\n"
            "      clock() >= inserted_at + ttl), else default. A hit makes it most recently used.\n"
            "    - len(cache): number of live (unexpired) entries.\n"
            "    \"\"\"\n\n"
            "    def __init__(self, capacity, clock):\n        raise NotImplementedError\n"
        ),
        "test_cache.py": (
            "import unittest\n\nfrom cache import Cache\n\n\n"
            "class Clock:\n    def __init__(self):\n        self.t = 0.0\n\n"
            "    def __call__(self):\n        return self.t\n\n\n"
            "class T(unittest.TestCase):\n"
            "    def setUp(self):\n        self.clock = Clock()\n        self.c = Cache(2, self.clock)\n\n"
            "    def test_lru(self):\n        c = self.c\n        c.put('a', 1); c.put('b', 2)\n"
            "        self.assertEqual(c.get('a'), 1)\n        c.put('c', 3)\n"
            "        self.assertIsNone(c.get('b'))\n        self.assertEqual(c.get('a'), 1)\n"
            "        self.assertEqual(c.get('c'), 3)\n\n"
            "    def test_replace_refreshes(self):\n        c = self.c\n        c.put('a', 1); c.put('b', 2); c.put('a', 9)\n"
            "        c.put('c', 3)\n        self.assertIsNone(c.get('b'))\n        self.assertEqual(c.get('a'), 9)\n\n"
            "    def test_ttl(self):\n        c = self.c\n        c.put('a', 1, ttl=5)\n        self.clock.t = 4.99\n"
            "        self.assertEqual(c.get('a'), 1)\n        self.clock.t = 5\n"
            "        self.assertIsNone(c.get('a'))\n        self.assertEqual(c.get('a', 'x'), 'x')\n\n"
            "    def test_expired_dropped_before_eviction(self):\n        c = self.c\n"
            "        c.put('a', 1, ttl=1); c.put('b', 2)\n        self.clock.t = 2\n        c.put('c', 3)\n"
            "        self.assertEqual(c.get('b'), 2)\n        self.assertEqual(c.get('c'), 3)\n"
            "        self.assertEqual(len(c), 2)\n\n"
            "    def test_len_counts_live(self):\n        c = self.c\n        c.put('a', 1, ttl=1)\n"
            "        self.assertEqual(len(c), 1)\n        self.clock.t = 1\n        self.assertEqual(len(c), 0)\n"
        ),
    },
    UNITTEST,
    {"cache.py": (
        "from collections import OrderedDict\n\n\n"
        "class Cache:\n"
        "    def __init__(self, capacity, clock):\n"
        "        self.capacity, self.clock, self.items = capacity, clock, OrderedDict()\n\n"
        "    def _live(self, key):\n        value, expires = self.items[key]\n"
        "        if expires is not None and self.clock() >= expires:\n"
        "            del self.items[key]\n            return False\n        return True\n\n"
        "    def _purge(self):\n        for key in list(self.items):\n            self._live(key)\n\n"
        "    def put(self, key, value, ttl=None):\n"
        "        expires = None if ttl is None else self.clock() + ttl\n"
        "        if key in self.items:\n            del self.items[key]\n"
        "        self._purge()\n"
        "        while len(self.items) >= self.capacity:\n            self.items.popitem(last=False)\n"
        "        self.items[key] = (value, expires)\n\n"
        "    def get(self, key, default=None):\n"
        "        if key in self.items and self._live(key):\n"
        "            self.items.move_to_end(key)\n            return self.items[key][0]\n"
        "        return default\n\n"
        "    def __len__(self):\n        self._purge()\n        return len(self.items)\n"
    )},
)


def materialise(t, root):
    for path, content in t["files"].items():
        full = os.path.join(root, path)
        os.makedirs(os.path.dirname(full) or root, exist_ok=True)
        with open(full, "w") as f:
            f.write(content)


def solve(t, root):
    s = t["_solution"]
    for path, content in s.items():
        if not path.startswith("_") and content is not None:
            open(os.path.join(root, path), "w").write(content)
    if "_replace" in s:
        path, old, new = s["_replace"]
        text = open(os.path.join(root, path)).read()
        assert text.count(old) == 1, (t["id"], old)
        open(os.path.join(root, path), "w").write(text.replace(old, new))
    if "_replace_nth" in s:
        path, old, new = s["_replace_nth"]
        text = open(os.path.join(root, path)).read()
        open(os.path.join(root, path), "w").write(text.replace(old, new))
    if "_script" in s:
        subprocess.run([sys.executable, "-c", s["_script"]], cwd=root, check=True)
    if "_sed" in s:
        old, new = s["_sed"]
        for base, _, names in os.walk(root):
            for name in names:
                if name.endswith(".py"):
                    p = os.path.join(base, name)
                    text = open(p).read()
                    open(p, "w").write(text.replace(old, new))
    if "_write" in s:
        path, content = s["_write"]
        open(os.path.join(root, path), "w").write(content)
    if "_json" in s:
        for path, value in s["_json"].items():
            open(os.path.join(root, path), "w").write(json.dumps(value, indent=2))


def check(t, root):
    # No bytecode: a same-size edit within one second would otherwise reuse a stale .pyc.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        t["check"], shell=True, cwd=root, capture_output=True, env=env
    ).returncode == 0


def main():
    ok = True
    for t in TASKS:
        with tempfile.TemporaryDirectory() as d:
            materialise(t, d)
            before = check(t, d)
            solve(t, d)
            # Exercise the same clean-workspace transfer as the CLI.
            with tempfile.TemporaryDirectory() as clean:
                materialise(t, clean)
                for path in t["editable_files"]:
                    src, dest = os.path.join(d, path), os.path.join(clean, path)
                    if os.path.exists(src):
                        with open(src, "rb") as source, open(dest, "wb") as target:
                            target.write(source.read())
                    elif os.path.isfile(dest):
                        os.remove(dest)
                after = check(t, clean)
        status = "ok" if (not before and after) else "BROKEN"
        ok &= status == "ok"
        print(f"{t['id']:<24} starts failing: {not before!s:<5} reference passes: {after!s:<5} {status}")
    out = os.path.join(HERE, "hard.jsonl")
    with open(out, "w") as f:
        f.write("// Harness stress suite (generated by gen_hard.py; every task verified solvable).\n")
        for t in TASKS:
            f.write(json.dumps({k: v for k, v in t.items() if not k.startswith("_")}) + "\n")
    print(f"wrote {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
