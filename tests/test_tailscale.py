import asyncio
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
spec = importlib.util.spec_from_file_location("tailscale_wda", ROOT / "scripts/tailscale_wda.py")
tailscale_wda = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tailscale_wda)


class ServeTests(unittest.TestCase):
    def serve(self, install_error=None):
        """Run serve() with a fake runner until the idle timeout; return what happened, in order."""
        events, stopped, ready = [], None, iter([False])

        async def install(cfg, force=True):
            events.append("install")
            if install_error:
                raise install_error

        async def launch(cfg):
            events.append("launch")
            try:
                await stopped.wait()
                events.append("runner exited cleanly")
            except asyncio.CancelledError:
                events.append("runner killed")
                raise

        def shutdown(cfg):
            events.append("shutdown")
            loop.call_soon_threadsafe(stopped.set)

        async def main():
            nonlocal loop, stopped
            # Python 3.9 binds an Event to the loop that exists when it is created.
            loop, stopped = asyncio.get_running_loop(), asyncio.Event()
            await tailscale_wda.serve({"host": "127.0.0.1", "wda_port": 1, "local_port": 0, "idle_minutes": 0.0001})

        loop = None
        with patch.object(tailscale_wda, "install", install), patch.object(tailscale_wda, "launch", launch), \
             patch.object(tailscale_wda, "shutdown_wda", shutdown), patch.object(tailscale_wda, "CHECK_SECONDS", 0.02), \
             patch.object(tailscale_wda, "wda_ready", lambda cfg: next(ready, True)), \
             self.assertRaises(SystemExit) as exit_:
            asyncio.run(main())
        self.assertEqual(exit_.exception.code, 0)
        return events

    def test_idle_stop_lets_the_runner_exit_before_the_tunnel_closes(self):
        self.assertEqual(self.serve(), ["install", "launch", "shutdown", "runner exited cleanly"])

    def test_failed_install_still_launches_the_installed_runner(self):
        with self.assertLogs(tailscale_wda.log, "WARNING"):
            self.assertIn("launch", self.serve(OSError("no Wi-Fi")))


class PairingPortTests(unittest.TestCase):
    CFG = {"udid": "PHONE", "host": "127.0.0.1"}

    def connect(self, open_ports, pairing_ports, reject=False, cfg=None):
        """Connect with a fake RemotePairing on pairing_ports; return (result, ports tried)."""
        tried = []

        class Service:
            def __init__(self, udid, host, port):
                self.port, self.handshake_info = port, None

            async def connect(self, autopair):
                tried.append(self.port)
                assert autopair is False
                if self.port in pairing_ports:
                    self.handshake_info = {"wireProtocolVersion": 26}
                if reject or self.port not in pairing_ports:
                    raise ConnectionResetError()

            async def close(self):
                pass

        async def scan(host, ports):
            return open_ports

        with patch.object(tailscale_wda, "open_ports", scan):
            return asyncio.run(tailscale_wda.connect_remote_pairing(cfg or dict(self.CFG), Service)), tried

    def test_usual_port_needs_no_scan(self):
        self.assertEqual(self.connect(None, {49152})[1], [49152])

    def test_moved_port_is_found_and_reused(self):
        cfg = dict(self.CFG)
        service, tried = self.connect([49152, 53119, 54000, 54552], {54552}, cfg=cfg)
        self.assertEqual((service.port, tried), (54552, [49152, 53119, 54000, 54552]))
        self.assertEqual(self.connect(None, {54552}, cfg=cfg)[1], [54552])

    def test_rejected_record_and_missing_service_are_told_apart(self):
        with self.assertRaisesRegex(ConnectionError, "pair-usb"):
            self.connect([54552], {54552}, reject=True)
        with self.assertRaisesRegex(ConnectionError, "not listening"):
            self.connect([53119], set())

    def test_open_ports_reports_only_listening_ports(self):
        async def main():
            async with await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                return port, await tailscale_wda.open_ports("127.0.0.1", [1, port])
        port, found = asyncio.run(main())
        self.assertEqual(found, [port])


if __name__ == "__main__":
    unittest.main()
