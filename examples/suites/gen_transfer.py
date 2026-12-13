#!/usr/bin/env python3
"""Build the transfer suite. Every starter passes its example but fails the full contract.

Only task inputs, the allowed output paths and executable checks are exported. Reference
solutions stay here. Run from the repository root with python3 examples/suites/gen_transfer.py.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from textwrap import dedent


def code(source):
    return dedent(source).strip() + "\n"


def case(name, split, module, contract, starter, example, checks, solution, extras=None):
    files = {module: code(starter), "example.py": code(example), **(extras or {})}
    task = {
        "id": name,
        "split": split,
        "prompt": (
            f"Fix {module}. The example in example.py already passes but misses edge cases. "
            f"{contract} Change only {module}. Use the Python standard library."
        ),
        "files": files,
        "editable_files": [module],
        "check": "python3 -B example.py && python3 -B -c " + shlex.quote(code(checks)),
    }
    return task, code(solution)


def cases():
    yield case(
        "calendar-gaps", "search", "planner/free.py",
        "free(window, busy, minimum) returns sorted maximal free intervals of length >= minimum "
        "as integer pairs inside a half-open window. Busy intervals can be unsorted, overlapping, "
        "adjacent, empty, or outside the window. Do not mutate the inputs. minimum is positive.",
        """
        def free(window, busy, minimum):
            start, end = window
            out = []
            for lo, hi in sorted(busy):
                if lo - start >= minimum:
                    out.append((start, lo))
                start = hi
            if end - start >= minimum:
                out.append((start, end))
            return out
        """,
        """
        from planner import free
        assert free((1, 8), [(3, 4)], 2) == [(1, 3), (4, 8)]
        """,
        """
        from planner import free
        from random import Random
        from itertools import groupby
        r = Random(811)
        for _ in range(130):
            a, b = sorted(r.sample(range(-12, 22), 2))
            minimum = r.randint(1, 6)
            busy = [tuple(sorted(r.choices(range(-20, 30), k=2))) for _ in range(r.randrange(11))]
            saved = list(busy)
            available = [t for t in range(a, b) if not any(lo <= t < hi for lo, hi in busy)]
            groups = groupby(enumerate(available), lambda item: item[1] - item[0])
            spans = [[v for _, v in g] for _, g in groups]
            want = [(s[0], s[-1]+1) for s in spans if len(s) >= minimum]
            assert free((a,b), busy, minimum) == want, (a,b,busy,want)
            assert busy == saved
        """,
        """
        def free(window, busy, minimum):
            cursor, end = window
            out = []
            for lo, hi in sorted(busy):
                if hi <= lo or hi <= cursor:
                    continue
                if lo >= end:
                    break
                if lo - cursor >= minimum:
                    out.append((cursor, lo))
                cursor = hi
            if end - cursor >= minimum:
                out.append((cursor, end))
            return out
        """,
        {"planner/__init__.py": "from .free import free\n"},
    )
    yield case(
        "penny-allocation", "search", "payments/allocate.py",
        "split(cents, weights) divides a signed integer amount among string keys in a dictionary "
        "of nonnegative integer weights. Allocate the absolute amount by largest remainder, "
        "breaking equal remainders by ascending key. Restore the sign and include zero shares. "
        "Reject negative weights, empty weights or zero total weight with ValueError. "
        "Inputs may exceed floating point precision. Do not mutate weights.",
        """
        def split(cents, weights):
            return {k: round(cents*w / sum(weights.values())) for k,w in weights.items()}
        """,
        """
        from payments import split
        assert split(900, {"a":2, "b":1}) == {"a":600, "b":300}
        """,
        """
        from payments import split
        from fractions import Fraction
        from random import Random
        r = Random(18)
        for invalid in ({}, {"a":0}, {"a":-1,"b":5}):
            try:
                split(0, invalid)
            except ValueError:
                continue
            raise AssertionError(invalid)
        for amount in [0, 1, -2, 77, 2**100 + 1, -(2**90 + 7)]:
            for i in range(23):
                weights = {k: (1 if i==0 else r.randrange(7)) for k in 'dcba'}
                if not sum(weights.values()):
                    continue
                saved = dict(weights)
                got = split(amount, weights)
                assert weights == saved and got.keys() == weights.keys()
                assert all(type(v) is int for v in got.values()) and sum(got.values()) == amount
                exact = {k: Fraction(abs(amount) * w, sum(weights.values())) for k,w in weights.items()}
                winners = sorted(weights, key=lambda k: (-(exact[k] % 1), k))
                delta = abs(amount) - sum(map(int, exact.values()))
                for k in weights:
                    assert got[k] == (-1 if amount<0 else 1) * (int(exact[k]) + (k in winners[:delta]))
        """,
        """
        def split(cents, weights):
            total = sum(weights.values())
            if total <= 0 or min(weights.values()) < 0:
                raise ValueError
            shares, residual = {}, []
            for key, weight in weights.items():
                shares[key], remainder = divmod(abs(cents) * weight, total)
                residual.append((-remainder, key))
            for _, key in sorted(residual)[:abs(cents)-sum(shares.values())]:
                shares[key] += 1
            return {k: -n if cents < 0 else n for k,n in shares.items()}
        """,
        {"payments/__init__.py": "from .allocate import split\n"},
    )
    yield case(
        "chunked-frames", "search", "frames.py",
        "decode(chunks) takes an iterable of byte strings. Yield each payload as bytes immediately "
        "when its frame completes, even if another chunk would block. Frames are decimal length, "
        "colon, that many arbitrary bytes, comma. ASCII digits only, 0..4096, no leading zeroes "
        "except 0. Allow empty input, empty chunks, concatenated and split frames. Raise ValueError "
        "on malformed data or incomplete input at end.",
        """
        def decode(chunks):
            for chunk in chunks:
                length, payload = chunk.split(b':',1)
                yield payload[:int(length)]
        """,
        """
        from frames import decode
        assert list(decode([b'3:cat,',b'0:,'])) == [b'cat',b'']
        """,
        r"""
        from frames import decode
        payloads = [b'', b'\x00,:\xff', b'11:ok,', b'\n', b'x'*4096]
        wire = b''.join(str(len(p)).encode() + b':' + p + b',' for p in payloads)
        for n in [1,2,3,7,19,4096,len(wire)]:
            chunks = (wire[i:i+n] for i in range(0, len(wire), n))
            assert list(decode(chunks)) == payloads
        assert list(decode([b'',b''])) == []
        def source():
            yield b'1:a,'
            raise AssertionError("read past the first complete frame")
        assert next(iter(decode(source()))) == b'a'
        for data in [b'0:', b'1', b'1:x', b':,', b'3:ab,', b'00:,', b'1:a;', b'+1:x,', b' 0:,',
                     b'1:a,2', b'4097:' + b'b'*4097 + b',', b'0:,!']:
            try:
                list(decode([data]))
            except ValueError:
                continue
            raise AssertionError(data[:16])
        """,
        """
        def decode(chunks):
            buf = bytearray()
            length = None
            for chunk in chunks:
                for n in chunk:
                    if length is None:
                        if n == 58 and buf:
                            length = int(buf)
                            buf.clear()
                        elif 48 <= n <= 57 and buf != b'0':
                            buf.append(n)
                            if int(buf) > 4096:
                                raise ValueError
                        else:
                            raise ValueError
                    elif len(buf) < length:
                        buf.append(n)
                    elif n == 44:
                        yield bytes(buf)
                        buf.clear()
                        length = None
                    else:
                        raise ValueError
            if length is not None or buf:
                raise ValueError
        """,
    )
    yield case(
        "parallel-build", "search", "build/layers.py",
        "layers(graph) takes a mapping of step names to lists of prerequisites. Return waves of "
        "simultaneously runnable steps. Each wave must be sorted and as early as possible. Allow "
        "duplicate edges and isolated steps. Raise ValueError for an unknown prerequisite or any "
        "cycle. Do not mutate graph. Chains of 2500 steps must work.",
        """
        def layers(graph):
            return [[step] for step in graph]
        """,
        """
        from build.layers import layers
        assert layers({"a": [], "b": ["a"]}) == [["a"], ["b"]]
        """,
        """
        import copy
        from random import Random
        from build.layers import layers
        for graph in [{"a":["z"]},{"b":["a"],"a":["b"]},{"a":[],"b":["b"]}]:
            try:
                layers(graph)
            except ValueError:
                continue
            raise AssertionError(graph)
        r = Random(42)
        for n in [0,1,12,26,90]:
            graph = {}
            for i in range(n):
                graph[str(i)] = [str(r.randrange(i)) for _ in range(r.randrange(5))] if i else []
            graph = dict(reversed(list(graph.items())))
            saved = copy.deepcopy(graph)
            result = layers(graph)
            assert graph == saved
            assert all(group and group == sorted(group) for group in result)
            assert sorted(x for group in result for x in group) == sorted(graph)
            times = {node:t for t,group in enumerate(result) for node in group}
            for node, deps in graph.items():
                assert times[node] == 1 + max((times[d] for d in deps), default=-1)
        chain = {str(i): [str(i+1)] for i in range(2499)}
        chain["2499"] = []
        assert layers(chain) == [[str(n)] for n in reversed(range(2500))]
        """,
        """
        def layers(graph):
            edges = {k:set(deps) for k,deps in graph.items()}
            children = {k:set() for k in graph}
            for k, deps in edges.items():
                for dep in deps:
                    if dep not in graph:
                        raise ValueError
                    children[dep].add(k)
            waves = []
            ready = [k for k in edges if not edges[k]]
            while ready:
                waves.append(sorted(ready))
                ready = []
                for step in waves[-1]:
                    for child in children[step]:
                        edges[child].remove(step)
                        if not edges[child]:
                            ready.append(child)
            if sum(map(len,waves)) != len(graph):
                raise ValueError
            return waves
        """,
        {"build/__init__.py": ""},
    )

    yield case(
        "detached-settings", "test", "profiles/layers.py",
        "resolve(*layers) folds JSON objects left to right. Recursively merge objects, treating "
        "non-object bases as empty. A null member removes that key. Lists and scalars replace "
        "whole values. Keys including dots are literal. The result must not alias any input, "
        "even inside lists. In particular empty objects merge, they do not replace.",
        """
        def resolve(*layers):
            out = {}
            for layer in layers:
                out.update(layer)
            return out
        """,
        """
        from profiles import resolve
        assert resolve({"cache":1}, {"cache":0}) == {"cache":0}
        """,
        """
        from profiles import resolve
        import copy
        x = {"db":{"port":1, "user":"u"}, "region":"A", "tags":[{"k":[]}]}
        y = {"db":{"port":0, "user":None}, "region":{}, "a.b":{"z":9}, "missing":None}
        z = {"db":{"tls":False}, "flags":[None,{"k":1}], "a.b":{}}
        orig = copy.deepcopy([x,y,z])
        result = resolve(x,y,z)
        assert result == {"db":{"port":0,"tls":False},"tags":[{"k":[]}],
                           "flags":[None,{"k":1}], "region":{}, "a.b":{"z":9}}
        result["tags"][0]["k"].append("changed")
        result["a.b"]["z"] = 1
        result["flags"][1]["k"] = 2
        assert [x,y,z] == orig
        assert resolve() == {}
        for base in [None, False, 0, [], "s"]:
            assert resolve({"a":base}, {"a":{"a":None,"b":1}}) == {"a":{"b":1}}
        assert resolve({"a":{"b":2}},{"a":None},{"a":{"c":[]}}) == {"a":{"c":[]}}
        assert resolve({"x":[1,2]}, {"x":[]}) == {"x":[]}
        """,
        """
        from copy import deepcopy

        def resolve(*layers):
            out = {}
            for layer in layers:
                for key, value in layer.items():
                    if value is None:
                        out.pop(key,None)
                    elif isinstance(value,dict):
                        base = out.get(key)
                        out[key] = resolve(base if isinstance(base,dict) else {}, value)
                    else:
                        out[key] = deepcopy(value)
            return out
        """,
        {"profiles/__init__.py": "from .layers import resolve\n"},
    )
    yield case(
        "leased-work", "test", "queueing/leases.py",
        "Implement Queue(ids) for distinct string ids in priority order. reserve(now, ttl) "
        "leases the earliest available id in the original order, returns (id, token) or None "
        "if unavailable. Token is a global integer starting at 1, incremented on successful "
        "reservation only. An item becomes available at now >= start + ttl. Reject ttl <= 0 "
        "with ValueError without changing state. ack(now, id, token) permanently removes only "
        "the matching unexpired lease and returns True. Otherwise return False without mutation. "
        "Calls have nondecreasing integer times. A stale ack must not cancel a new lease.",
        """
        class Queue:
            def __init__(self, ids):
                self.ids = list(ids)
            def reserve(self, now, ttl):
                return (self.ids.pop(0), 1) if self.ids else None
            def ack(self, now, id, token):
                return True
        """,
        """
        from queueing import Queue
        q = Queue(["job"])
        assert q.reserve(0,1) == ("job",1)
        assert q.ack(0,"job",1) is True
        assert q.reserve(2,1) is None
        """,
        """
        from queueing import Queue
        q = Queue(["z","a","m"])
        for bad in [0, -3]:
            try:
                q.reserve(0,bad)
            except ValueError:
                continue
            raise AssertionError(bad)
        assert q.reserve(1,3) == ("z",1)
        assert q.reserve(1,4) == ("a",2)
        assert q.reserve(2,2) == ("m",3)
        assert q.reserve(3,1) is None
        assert not q.ack(4,"z",1)
        assert q.reserve(4,5) == ("z",4)
        assert q.ack(4,"z",1) is False
        assert q.ack(4,"a",4) is False
        assert q.reserve(4,2) == ("m",5)
        assert q.ack(4,"m",5) is True
        assert not q.ack(4,"m",5)
        assert q.ack(4,"a",2) is True
        assert not q.ack(5,"missing",2)
        assert q.reserve(8,2) is None
        for token in range(6,130):
            assert q.reserve(token+3, 1) == ("z",token)
            assert q.reserve(token+3, 1) is None
            assert q.ack(token+3,"z",token-1) is False
        assert q.ack(132,"z",129) is True
        assert q.reserve(133,1) is None
        """,
        """
        class Queue:
            def __init__(self, ids):
                self.slots = dict.fromkeys(ids)
                self.sequence = 0
            def reserve(self, now, ttl):
                if ttl <= 0:
                    raise ValueError
                for key, lease in self.slots.items():
                    if lease is None or lease[0] <= now:
                        self.sequence += 1
                        self.slots[key] = (now+ttl,self.sequence)
                        return key,self.sequence
            def ack(self, now, id, token):
                lease = self.slots.get(id)
                if lease and lease[1] == token and now < lease[0]:
                    del self.slots[id]
                    return True
                return False
        """,
        {"queueing/__init__.py": "from .leases import Queue\n"},
    )
    yield case(
        "event-replay", "test", "ledger/replay.py",
        "replay(events) receives a one-shot iterable of JSON objects with key (string), "
        "rev (integer), writer (string) and value. For each key choose the greatest (rev, writer) "
        "lexicographically, regardless of arrival order. Duplicate records are identical. A "
        "winning null value deletes the key. Preserve other falsey values. Return a dictionary "
        "in sorted key order detached from inputs.",
        """
        def replay(events):
            return {e['key']:e['value'] for e in events if e['value']}
        """,
        """
        from ledger.replay import replay
        assert replay([{"key":"k","rev":1,"writer":"a","value":5}]) == {"k":5}
        """,
        """
        import copy
        from ledger.replay import replay
        from random import Random
        rng = Random(170)
        assert replay(iter([])) == {}
        entries = []
        expected = {}
        for i, value in enumerate([0, False, [], {}, "", None, [5], {"old":False}]):
            key = str(i)
            for rev, writer, item in [(32,"b",value),(31,"z",3),(32,"a",9),(-2,"c",8)]:
                entries.append(dict(key=key, rev=rev, writer=writer, value=item))
            if value is not None:
                expected[key] = copy.deepcopy(value)
        for _ in range(30):
            rows = entries + entries[:8]
            rng.shuffle(rows)
            clean = copy.deepcopy(rows)
            got = replay(iter(rows))
            assert list(got) == sorted(expected) and got == expected
            assert type(got["0"]) is int and got["1"] is False
            got["6"].append("test")
            got["7"]["old"] = True
            assert rows == clean
        """,
        """
        from copy import deepcopy
        def replay(events):
            latest = {}
            for event in events:
                key = event['key']
                rank = event['rev'], event['writer']
                if key not in latest or rank > latest[key][0]:
                    latest[key] = rank, event['value']
            return {k:deepcopy(latest[k][1]) for k in sorted(latest) if latest[k][1] is not None}
        """,
        {"ledger/__init__.py": ""},
    )
    yield case(
        "rolling-meter", "test", "metrics/peak.py",
        "peaks(samples, span) receives a one-pass iterable of integer (time, value) pairs sorted "
        "by nondecreasing time. For each sample immediately yield the maximum value over all "
        "samples seen so far with time in (current_time - span, current_time], including ties. "
        "Do not read ahead. Reject span <= 0 and decreasing times with ValueError. Use a monotone "
        "queue for amortized constant work per sample and bounded memory.",
        """
        def peaks(samples, span):
            peak = None
            for t, x in samples:
                if peak is None or x > peak:
                    peak = x
                yield peak
        """,
        """
        from metrics import peaks
        assert list(peaks([(0,4),(1,3),(2,6)],3)) == [4,4,6]
        """,
        """
        from metrics import peaks
        from random import Random
        rng = Random(81)
        for span in [1,2,10,30]:
            times = sorted(rng.choices(range(100), k=500))
            rows = [(t,rng.randint(-100,0)) for t in times]
            expected = [max(x for s,x in rows[:i+1] if s>t-span) for i,t in enumerate(times)]
            assert list(peaks(iter(rows),span)) == expected
        def guard():
            yield (1,-1)
            raise AssertionError("read ahead")
        assert next(iter(peaks(guard(),3))) == -1
        for rows,span in [([],0),([(1,2)],-1),([(2,1),(1,2)],10)]:
            try:
                list(peaks(rows,span))
            except ValueError:
                continue
            raise AssertionError((rows,span))
        # Count comparisons instead of using a machine-dependent speed threshold.
        class Number(int):
            count = 0
            def _count(op):
                def f(self, other):
                    Number.count += 1
                    if Number.count > 40000:
                        raise AssertionError("rescanned window")
                    return op(self,other)
                return f
            __lt__ = _count(int.__lt__)
            __le__ = _count(int.__le__)
            __ge__ = _count(int.__ge__)
            __gt__ = _count(int.__gt__)
        rows = ((i,Number(-i)) for i in range(6000))
        assert list(peaks(rows,3000)) == [-max(0,i-2999) for i in range(6000)]
        """,
        """
        from collections import deque
        def peaks(samples, span):
            if span <= 0:
                raise ValueError
            q = deque()
            for t,x in samples:
                if q and t < q[-1][0]:
                    raise ValueError
                while q and q[0][0] <= t-span:
                    q.popleft()
                while q and q[-1][1] <= x:
                    q.pop()
                q.append((t,x))
                yield q[0][1]
        """,
        {"metrics/__init__.py": "from .peak import peaks\n"},
    )


def verify(task, reference):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, text in task["files"].items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(text, encoding="utf-8")

        def run(command):
            return subprocess.run(command, cwd=root, shell=True, timeout=15, capture_output=True,
                                  env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

        if run("python3 -B example.py").returncode:
            raise RuntimeError(f"{task['id']} failed its example on the starter")
        if not run(task["check"]).returncode:
            raise RuntimeError(f"{task['id']} accepted the partial solution")
        (root / task["editable_files"][0]).write_text(reference, encoding="utf-8")
        result = run(task["check"])
        if result.returncode:
            raise RuntimeError(f"{task['id']} rejected reference: {result.stderr.decode()}")


if __name__ == "__main__":
    rows = []
    for task, reference in cases():
        verify(task, reference)
        print(f"{task['id']:<24} example passed, partial fix rejected, reference passed")
        rows.append(json.dumps(task))
    Path(__file__).with_name("transfer.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
