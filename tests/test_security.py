"""セキュリティ修正のリグレッションテスト"""

import http.client
import json
import py_compile
import secrets
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import catan_engine as ce
import catan_log
import play_catan
from catan_table import FRAME, Table, custom_map
from play_catan import (
    MAX_HOLDS_PER_TURN,
    PollerGuard,
    RateLimiter,
    Room,
    Server,
    Handler,
    clean_name,
    parse_host_header,
)

catan_log.LOG_DIR = Path(tempfile.mkdtemp())


def _start_server(max_connections=16):
    srv = Server(("127.0.0.1", 0), Handler, max_connections=max_connections)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    return srv, port


def _raw_http(port, raw_bytes):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(raw_bytes)
        chunks = []
        while True:
            try:
                data = s.recv(4096)
            except (TimeoutError, ConnectionError):
                break
            if not data:
                break
            chunks.append(data)
            if b"\r\n\r\n" in b"".join(chunks):
                head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
                for line in head.split(b"\r\n"):
                    if line.lower().startswith(b"content-length:"):
                        need = int(line.split(b":", 1)[1].strip())
                        if len(body) >= need:
                            return b"".join(chunks)
        return b"".join(chunks)


class TestHttpSecurity(unittest.TestCase):
    def setUp(self):
        self.old_room = play_catan.ROOM
        self.old_rl = play_catan.RATE_LIMITER
        self.old_pg = play_catan.POLLER_GUARD
        play_catan.ROOM = Room()
        play_catan.RATE_LIMITER = RateLimiter()
        play_catan.POLLER_GUARD = PollerGuard()
        self.srv, self.port = _start_server()
        self.addCleanup(self._teardown)

    def _teardown(self):
        self.srv.shutdown()
        self.srv.server_close()
        play_catan.ROOM = self.old_room
        play_catan.RATE_LIMITER = self.old_rl
        play_catan.POLLER_GUARD = self.old_pg

    def req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = dict(headers or {})
            payload = None
            if body is not None:
                if isinstance(body, (bytes, bytearray)):
                    payload = body
                else:
                    payload = json.dumps(body).encode("utf-8")
                    hdrs.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def test_host_header_validation(self):
        self.assertEqual(parse_host_header("localhost:5002"), ("localhost", 5002))
        self.assertEqual(parse_host_header("LOCALHOST:5002"), ("localhost", 5002))
        self.assertEqual(parse_host_header("127.0.0.1:5002"), ("127.0.0.1", 5002))
        self.assertEqual(parse_host_header("[::1]:5002"), ("[::1]", 5002))
        self.assertEqual(parse_host_header("[::1]"), ("[::1]", None))
        for bad in (
            "",
            "evil.com:5002",
            "evil.com",
            "127.0.0.1:0",
            "127.0.0.1:70000",
            "127.0.0.1:05002",
            "[not-ipv6]:5002",
            "[127.0.0.1]:5002",
            "localhost:5002 extra",
            "127.0.0.1:5002:80",
        ):
            self.assertIsNone(parse_host_header(bad), msg=bad)

        status, _, _ = self.req("GET", "/", headers={"Host": f"evil.com:{self.port}"})
        self.assertEqual(status, 403)

        # Duplicate Host header must be rejected
        raw = (
            f"GET / HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Host: evil.com:{self.port}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        res = _raw_http(self.port, raw)
        self.assertTrue(res.startswith(b"HTTP/1.1 403"), msg=res[:80])

    def test_origin_fetch_metadata_and_content_type(self):
        host = f"127.0.0.1:{self.port}"
        body = {"seats": ["ai", "ai", "ai"]}

        # Origin scheme / suffix bypass attempts rejected
        for bad_origin in (
            f"https://{host}",
            f"http://evil.com//{host}",
            "http://evil.com",
            f"http://{host}/path",
            "null",
        ):
            st, _, _ = self.req("POST", "/api/new", body, {"Host": host, "Origin": bad_origin})
            self.assertEqual(st, 403, msg=bad_origin)

        # Sec-Fetch-Site cross-site / same-site / none rejected on POST
        for bad_sfs in ("cross-site", "same-site", "none"):
            st, _, _ = self.req("POST", "/api/new", body, {"Host": host, "Sec-Fetch-Site": bad_sfs})
            self.assertEqual(st, 403, msg=bad_sfs)

        # Cross-origin Referer rejected when Origin is absent
        st, _, _ = self.req("POST", "/api/new", body, {"Host": host, "Referer": "http://evil.com/page"})
        self.assertEqual(st, 403)

        # Non-JSON Content-Type rejected (415)
        st, _, _ = self.req(
            "POST",
            "/api/new",
            json.dumps(body).encode(),
            {"Host": host, "Content-Type": "text/plain"},
        )
        self.assertEqual(st, 415)

        # Transfer-Encoding rejected (400)
        raw = (
            f"POST /api/new HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"Connection: close\r\n\r\n0\r\n\r\n"
        ).encode("ascii")
        self.assertTrue(_raw_http(self.port, raw).startswith(b"HTTP/1.1 400"))

        # Oversized body rejected (413)
        st, _, _ = self.req(
            "POST",
            "/api/new",
            b"{" + b" " * 70000 + b"}",
            {"Host": host, "Content-Type": "application/json"},
        )
        self.assertEqual(st, 413)

        # Deeply nested JSON returns 400, not 500
        deep = b'{"a":' + b"[" * 2000 + b"]" * 2000 + b"}"
        st, _, _ = self.req("POST", "/api/new", deep, {"Host": host, "Content-Type": "application/json"})
        self.assertEqual(st, 400)

        # Valid POST with same-origin headers succeeds
        st, _, _ = self.req(
            "POST",
            "/api/new",
            body,
            {"Host": host, "Origin": f"http://{host}", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(st, 200)

    def test_state_token_header_only_and_cross_site_blocked(self):
        host = f"127.0.0.1:{self.port}"
        st, _, data = self.req("POST", "/api/new", {"seats": ["human", "ai", "ai"], "name": "Host"})
        self.assertEqual(st, 200)
        tok = json.loads(data)["token"]
        self.assertIsNotNone(tok)

        # Cross-site GET /api/state rejected
        st, _, _ = self.req("GET", "/api/state?since=0", headers={"Host": host, "Sec-Fetch-Site": "cross-site"})
        self.assertEqual(st, 403)
        st, _, _ = self.req("GET", "/api/state?since=0", headers={"Host": host, "Sec-Fetch-Site": "same-site"})
        self.assertEqual(st, 403)

        # Token in query string is NOT accepted
        st, _, data = self.req("GET", f"/api/state?since=0&token={tok}", headers={"Host": host})
        self.assertEqual(st, 200)
        self.assertIsNone(json.loads(data)["me"])

        # Token in X-Catan-Token header IS accepted
        st, _, data = self.req("GET", "/api/state?since=0", headers={"Host": host, "X-Catan-Token": tok})
        self.assertEqual(st, 200)
        self.assertIsNotNone(json.loads(data)["me"])

        # Invalid since does not leak Python exception message
        st, _, data = self.req("GET", "/api/state?since=notanumber", headers={"Host": host})
        self.assertEqual(st, 400)
        self.assertNotIn("invalid literal", data.decode("utf-8"))

    def test_security_headers_and_csp(self):
        host = f"127.0.0.1:{self.port}"
        st, hdrs, _ = self.req("GET", "/", headers={"Host": host})
        self.assertEqual(st, 200)
        lower = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(lower.get("x-content-type-options"), "nosniff")
        self.assertEqual(lower.get("x-frame-options"), "DENY")
        self.assertEqual(lower.get("referrer-policy"), "no-referrer")
        self.assertEqual(lower.get("cache-control"), "no-store")
        csp = lower.get("content-security-policy", "")
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertNotIn(" ws:;", csp)
        self.assertIn("wss:", csp)

        st, hdrs, _ = self.req("GET", "/theme/tiles_1/wood", headers={"Host": host})
        self.assertEqual(st, 200)
        lower = {k.lower(): v for k, v in hdrs.items()}
        self.assertEqual(lower.get("x-content-type-options"), "nosniff")
        self.assertEqual(lower.get("x-frame-options"), "DENY")
        self.assertEqual(lower.get("referrer-policy"), "no-referrer")

    def test_log_authorization_for_non_host(self):
        host = f"127.0.0.1:{self.port}"
        with play_catan.ROOM.lock:
            host_tok = play_catan.ROOM.new({"seats": ["human", "human", "ai"], "name": "H"})["token"]
            guest_tok = play_catan.ROOM.join({"name": "G"})["token"]
            t = play_catan.ROOM.table
            # Mark player 0 as winner so log download is unlocked
            t.state.player_state[f"P{t.turn}_ACTUAL_VICTORY_POINTS"] = 10
            t.write_log()

        with mock.patch.object(Handler, "is_host", return_value=False):
            # Unauthenticated non-host cannot download log
            st, _, _ = self.req("GET", "/api/log", headers={"Host": host})
            self.assertEqual(st, 403)
            # Seated guest with X-Catan-Token CAN download log
            st, _, data = self.req("GET", "/api/log", headers={"Host": host, "X-Catan-Token": guest_tok})
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(data)["format"], "catan-log/1")

        # Loopback host CAN download log
        st, _, data = self.req("GET", "/api/log", headers={"Host": host, "X-Catan-Token": host_tok})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(data)["format"], "catan-log/1")

    def test_connection_limit_returns_503(self):
        srv, port = _start_server(max_connections=1)
        try:
            # Hold the single slot open with an idle TCP connection
            blocker = socket.create_connection(("127.0.0.1", port), timeout=5)
            try:
                time.sleep(0.1)
                res = _raw_http(port, f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode())
                self.assertTrue(res.startswith(b"HTTP/1.1 503"), msg=res[:80])
            finally:
                blocker.close()
        finally:
            srv.shutdown()
            srv.server_close()


class TestValidationAndAuthorization(unittest.TestCase):
    def _setup_two_humans_ai_turn(self):
        room = Room()
        room.lock.acquire()
        self.addCleanup(room.lock.release)
        t1 = room.new({"seats": ["human", "human", "ai"], "name": "A"})["token"]
        t2 = room.join({"name": "B"})["token"]
        t = room.table
        while t.state.is_initial_build_phase:
            if not t.ai_step():
                t.play(t.game.playable_actions[0])
            room.changed()
        ai_seat = next(i for i in range(t.n) if t.is_ai(i))
        s = t.state
        s.current_turn_index = s.current_player_index = ai_seat
        s.current_prompt = ce.ActionPrompt.PLAY_TURN
        s.player_state[f"P{ai_seat}_HAS_ROLLED"] = True
        for i in range(t.n):
            for r in ce.RESOURCES:
                s.player_state[f"P{i}_{r}_IN_HAND"] = 4
        t.game.playable_actions = t.game._generate_playable_actions()
        room.changed()
        return room, room.seat_of(t1), room.seat_of(t2), ai_seat

    def test_strict_types_and_clean_name(self):
        self.assertEqual(clean_name("A\u202eB\x00\u200bC", []), "ABC")
        with self.assertRaises(ValueError):
            clean_name(["not", "a", "string"], [])

        room, s1, s2, ai_seat = self._setup_two_humans_ai_turn()
        t = room.table
        offer = t.propose(ai_seat, [s1, s2], (1, 0, 0, 0, 0), (0, 1, 0, 0, 0))

        # reply requires genuine bool (string "false" must NOT be coerced to True)
        with self.assertRaises(ValueError):
            room.act(s1, {"do": "reply", "id": offer.id, "yes": "false"})
        with self.assertRaises(ValueError):
            room.act(s1, {"do": "reply", "id": True, "yes": True})
        self.assertEqual(offer.replies[s1], "wait")

        # confirm requires genuine int (bool True must NOT match seat 1)
        room.act(s1, {"do": "reply", "id": offer.id, "yes": True})
        with self.assertRaises(ValueError):
            room.act(ai_seat, {"do": "confirm", "id": offer.id, "partner": bool(s1)})

        # offer parent=0 must be rejected, not treated as None
        with self.assertRaises(ValueError):
            room.act(s2, {"do": "offer", "to": [ai_seat], "give": [1, 0, 0, 0, 0], "get": [0, 1, 0, 0, 0], "parent": 0})
        # huge `to` array rejected
        with self.assertRaises(ValueError):
            room.act(s2, {"do": "offer", "to": [ai_seat] * 10, "give": [1, 0, 0, 0, 0], "get": [0, 1, 0, 0, 0]})

        # replace rejects bool seat
        with self.assertRaises(ValueError):
            room.replace(True)

        # new rejects invalid seat kinds / non-bool options without mutating table
        before = room.table
        with self.assertRaises(ValueError):
            room.new({"seats": ["human", "hacker", "ai"]})
        with self.assertRaises(ValueError):
            room.new({"seats": ["ai", "ai", "ai"], "nego": "false"})
        self.assertIs(room.table, before)

        # p2p_views rejects prototype-polluting peer IDs
        with self.assertRaises(ValueError):
            room.p2p_views({"__proto__": None})
        with self.assertRaises(ValueError):
            room.p2p_views({"constructor": None})

    def test_hold_authorization_and_turn_limit(self):
        room, s1, s2, ai_seat = self._setup_two_humans_ai_turn()
        # s1 takes hold
        room.act(s1, {"do": "hold", "on": True})
        self.assertEqual(room.hold[0], s1)
        # s2 cannot cancel or steal s1's hold
        with self.assertRaises(ValueError):
            room.act(s2, {"do": "hold", "on": False})
        with self.assertRaises(ValueError):
            room.act(s2, {"do": "hold", "on": True})
        self.assertEqual(room.hold[0], s1)
        # s2 proposing does not clear s1's hold
        room.act(s2, {"do": "offer", "to": [ai_seat], "give": [1, 0, 0, 0, 0], "get": [0, 1, 0, 0, 0]})
        self.assertEqual(room.hold[0], s1)
        # non-bool `on` rejected
        with self.assertRaises(ValueError):
            room.act(s1, {"do": "hold", "on": "false"})
        # s1 can release and re-acquire up to MAX_HOLDS_PER_TURN, then blocked
        room.act(s1, {"do": "hold", "on": False})
        self.assertIsNone(room.hold)
        for _ in range(MAX_HOLDS_PER_TURN - 1):
            room.act(s1, {"do": "hold", "on": True})
            room.act(s1, {"do": "hold", "on": False})
        with self.assertRaises(ValueError):
            room.act(s1, {"do": "hold", "on": True})

    def test_offer_spam_cap_and_non_trade_phase(self):
        room, s1, s2, ai_seat = self._setup_two_humans_ai_turn()
        t = room.table
        for _ in range(Table.MAX_PLAYER_TURN_OFFERS):
            room.act(s1, {"do": "offer", "to": [ai_seat], "give": [1, 0, 0, 0, 0], "get": [0, 1, 0, 0, 0]})
        with self.assertRaises(ValueError):
            room.act(s1, {"do": "offer", "to": [ai_seat], "give": [1, 0, 0, 0, 0], "get": [0, 1, 0, 0, 0]})

        # Leaving PLAY_TURN (e.g. moving robber) closes open offers and blocks replies
        offer = t.open_offers()[-1]
        t.state.current_prompt = ce.ActionPrompt.MOVE_ROBBER
        t.drop_impossible()
        self.assertEqual(offer.status, "withdrawn")
        with self.assertRaises(ValueError):
            t.reply(ai_seat, offer, False)

    def test_custom_map_rejects_malformed_inputs(self):
        cmap = ce.build_map("BASE", rng=ce.random.Random(1))
        geo = catan_log.Geometry(cmap)
        tiles = [[t["r"], t["n"]] for t in geo.board()]
        ports = {str(e): r for e, r in geo.ports.items()}
        # Leading zero edge key rejected
        bad_ports = dict(ports)
        first_k = next(iter(bad_ports))
        bad_ports["0" + first_k] = bad_ports.pop(first_k)
        with self.assertRaises(ValueError):
            custom_map(tiles, bad_ports)
        with self.assertRaises(ValueError):
            custom_map(tiles + [["wood", 2]], ports)

    def test_csprng_default_and_seeded_determinism(self):
        players = [ce.Player(c) for c in (ce.Color.RED, ce.Color.BLUE, ce.Color.ORANGE)]
        live = ce.Game(players)
        self.assertIsInstance(live.rng, secrets.SystemRandom)
        seeded = ce.Game(players, seed=42)
        self.assertNotIsInstance(seeded.rng, secrets.SystemRandom)


class TestFilesystemAndLimits(unittest.TestCase):
    def test_find_themes_blocks_dirs_oversize_and_symlinks(self):
        root = Path(tempfile.mkdtemp())
        theme = root / "badtheme"
        theme.mkdir()
        (theme / "forests.png").mkdir()  # directory with image extension
        (theme / "hills.png").write_bytes(b"ok")
        big = theme / "pastures.png"
        big.write_bytes(b"x" * 10)
        with mock.patch.object(play_catan, "THEMES", root), mock.patch.object(play_catan, "MAX_THEME_IMAGE_BYTES", 5):
            found = play_catan.find_themes()
            self.assertEqual(set(found["badtheme"].keys()), {"brick"})

        # Mocked symlink inside theme is ignored
        with mock.patch.object(play_catan, "THEMES", root), mock.patch.object(Path, "is_symlink", return_value=True):
            self.assertEqual(play_catan.find_themes(), {})

    def test_log_write_failure_does_not_crash_game(self):
        t = Table([{"name": f"P{i}", "ai": True} for i in range(3)], seed=3)
        with mock.patch.object(t.log, "save", side_effect=OSError("disk full")):
            t.write_log(ce.Action(t.state.colors[0], ce.ActionType.END_TURN, None))

    def test_rate_limiter_and_poller_guard(self):
        rl = RateLimiter(max_clients=4)
        self.assertTrue(rl.allow("a", 2, 10.0))
        self.assertTrue(rl.allow("a", 2, 10.0))
        self.assertFalse(rl.allow("a", 2, 10.0))

        pg = PollerGuard(total_limit=3, per_ip_limit=2)
        self.assertTrue(pg.acquire("1.1.1.1"))
        self.assertTrue(pg.acquire("1.1.1.1"))
        self.assertFalse(pg.acquire("1.1.1.1"))
        self.assertTrue(pg.acquire("2.2.2.2"))
        self.assertFalse(pg.acquire("3.3.3.3"))
        pg.release("1.1.1.1")
        self.assertTrue(pg.acquire("3.3.3.3"))

    def test_html_and_research_script_hardening(self):
        html = (ROOT / "catan_table.html").read_text(encoding="utf-8")
        self.assertIn('http-equiv="Content-Security-Policy"', html)
        self.assertNotIn("&token=", html)
        self.assertIn("X-Catan-Token", html)
        self.assertIn("isSafePeerId", html)
        self.assertIn("downloadReplayJson", html)
        self.assertIn("catan-p2p-kdf-v3", html)
        self.assertIn("seenIvs", html)

        # Ensure research/play_negibot.py compiles cleanly
        py_compile.compile(str(ROOT / "research" / "play_negibot.py"), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
