#!/usr/bin/env python3
"""Run WDA over a private network (Tailscale) instead of USB.

Run with the pymobiledevice3 venv created by scripts/tailscale_setup.sh.

  serve     Started by the plugin's `pua_setup start` job in network mode (never on its own):
            forwards 127.0.0.1:<local_port> to the phone's WDA, launches the runner over
            the network if needed, and shuts WDA down after idle_minutes without requests.
  pair-usb  One-time, phone on USB: create the RemotePairing record without a prompt.
            iOS refuses new pairings over the network.
  probe     Open the developer tunnel over the network and list the installed runner.
  install   Install the last built runner over the network (serve does this when it changed).
  launch    Launch the runner once in the foreground (debugging).

Launching needs the phone's Wi-Fi to be on (any network). iOS only listens for
RemotePairing (port 49152, or a random higher one) while Wi-Fi is up. Control and the screen stream work
over cellular too. lockdownd (62078) resets requests over the network on iOS 27,
so this uses RemotePairing plus pymobiledevice3's no-root userspace tunnel.
"""
import argparse
import asyncio
import contextlib
import json
import logging
import os
import plistlib
from pathlib import Path
import sys
import time
import urllib.request

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))
from wda_screen import network_target  # noqa: E402
from wda_setup import _read_json, _write_json, state_directory  # noqa: E402

REMOTE_PAIRING_PORT = 49152  # iOS moves to another dynamic port when this one is taken
DYNAMIC_PORTS = range(49152, 65536)
SCAN_CONCURRENCY = 128
HANDSHAKE_SECONDS = 8
CHECK_SECONDS = 15
LAUNCH_GRACE_SECONDS = 120
SHUTDOWN_GRACE_SECONDS = 10
log = logging.getLogger("iphone-use-tailscale")


def settings():
    state = Path(state_directory()).expanduser()
    config = json.loads((state / "config.json").read_text())
    network = network_target(state)
    if not network:
        raise SystemExit(f"Missing or invalid {state / 'network.json'}; run scripts/tailscale_setup.sh HOST.")
    return {"udid": config["udid"], "runner": config["bundle_id"] + ".xctrunner",
            "local_port": config.get("local_port", 18100), **network}


async def open_ports(host, ports, timeout=2):
    """The ports that accept a TCP connection. The whole dynamic range takes a few seconds."""
    limit, found = asyncio.Semaphore(SCAN_CONCURRENCY), []

    async def check(port):
        async with limit:
            with contextlib.suppress(OSError, asyncio.TimeoutError):
                _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
                writer.close()
                found.append(port)

    await asyncio.gather(*map(check, ports))
    return sorted(found)


async def connect_remote_pairing(cfg, service_class):
    """Connect to RemotePairing on whichever port the phone has it now.

    Bonjour announces the port, but only on the phone's own network, so look for it on the host.
    """
    async def attempt(port):
        service = service_class(cfg["udid"], cfg["host"], port)
        try:
            await asyncio.wait_for(service.connect(autopair=False), HANDSHAKE_SECONDS)  # never prompt; pair-usb creates the record
            return service
        except Exception as error:
            await service.close()
            # Only RemotePairing answers the handshake, so this is the right port but not a valid record.
            if service.handshake_info:
                raise ConnectionError("The phone rejected this Mac's pairing record. "
                                      "Connect it over USB and run pair-usb again.") from error
            return None

    first = cfg.get("pairing_port", REMOTE_PAIRING_PORT)
    if service := await attempt(first):
        return service
    ports = [port for port in await open_ports(cfg["host"], DYNAMIC_PORTS) if port != first]
    # At once: other services on these ports just stay silent until the timeout.
    results = await asyncio.gather(*map(attempt, ports), return_exceptions=True)
    for port, result in zip(ports, results):
        if isinstance(result, BaseException):
            raise result
        if result:
            log.info("RemotePairing found on port %s", port)
            cfg["pairing_port"] = port
            return result
    raise ConnectionError(f"RemotePairing is not listening on {cfg['host']} (is the phone's Wi-Fi on?)")


def remote_tunnel(cfg):
    """A UserspaceRsdTunnel whose provider is RemotePairing on the host rather than USB lockdown."""
    from pymobiledevice3.remote import tunnel_service, userspace_tunnel

    async def provider(serial, autopair, remotepairing_fallback=True):
        return await connect_remote_pairing(cfg, tunnel_service.RemotePairingTunnelService), None

    userspace_tunnel._create_no_root_tunnel_provider = provider
    return userspace_tunnel.UserspaceRsdTunnel(serial=cfg["udid"])


async def install(cfg, force=True):
    """Install the built runner. Unlike xcodebuild over USB, a RemotePairing launch only
    starts what is already on the phone, so a rebuild has to be installed separately."""
    from pymobiledevice3.services.installation_proxy import InstallationProxyService
    state = Path(state_directory()).expanduser()
    build, marker = _read_json(state / "build.json", {}), state / "network-installed.json"
    if not force and _read_json(marker, {}) == build:
        return
    apps = list((state / "derived_data/Build/Products").glob("Debug-iphoneos/*-Runner.app"))
    if len(apps) != 1 or not build:
        raise RuntimeError("no built runner; run pua_setup build")
    log.info("installing the rebuilt runner over %s", cfg["host"])
    async with remote_tunnel(cfg) as rsd:
        async with InstallationProxyService(lockdown=rsd) as proxy:
            await proxy.install_from_local(str(apps[0]), developer=True)
    _write_json(marker, build)
    log.info("runner installed")


async def launch(cfg):
    """Open the tunnel and run the WDA runner. Returns only when the test session ends."""
    from pymobiledevice3.services.dvt.testmanaged.xcuitest import TestConfig, XCUITestService
    async with remote_tunnel(cfg) as rsd:
        test = await TestConfig.create_for(rsd, cfg["runner"], None)
        test.runner_app_env = {"USE_PORT": str(cfg["wda_port"]), "MJPEG_SERVER_PORT": str(cfg["mjpeg_port"])}
        log.info("launching %s over %s", cfg["runner"], cfg["host"])
        await XCUITestService(rsd).run(test)


async def probe(cfg):
    from pymobiledevice3.services.installation_proxy import InstallationProxyService
    async with remote_tunnel(cfg) as rsd:
        async with InstallationProxyService(lockdown=rsd) as proxy:
            apps = await proxy.get_apps(application_type="User")
        print(json.dumps({"tunnel": True, "ios": rsd.product_version,
                          "runner_installed": cfg["runner"] in apps}))


async def pair_usb(cfg):
    from pymobiledevice3.exceptions import RemotePairingCompletedError
    from pymobiledevice3.lockdown import create_using_usbmux
    from pymobiledevice3.remote.tunnel_service import RemotePairingLockdownService
    lockdown = await create_using_usbmux(serial=cfg["udid"])
    service = await RemotePairingLockdownService.create(lockdown)
    try:
        await service.connect(autopair=True)
        print("RemotePairing record already valid.")
    except RemotePairingCompletedError:
        # Without this, the identifier the phone knows this Mac by is derived from the current
        # hostname, and the record stops working when DHCP or a VPN changes it.
        record = plistlib.loads(service.pair_record_path.read_bytes())
        record["host_identifier"] = service.identifier
        service.pair_record_path.write_bytes(plistlib.dumps(record))
        print(f"Paired over USB; record saved to {service.pair_record_path}. You can unplug the phone.")
    finally:
        await service.close()
        await lockdown.close()


def wda_ready(cfg):
    try:
        with urllib.request.urlopen(f"http://{cfg['host']}:{cfg['wda_port']}/status", timeout=5) as response:
            return json.load(response).get("value", {}).get("ready") is True
    except Exception:
        return False


class Forward:
    """127.0.0.1:<local_port> -> phone WDA. Loopback only: WDA has no authentication."""

    def __init__(self, cfg):
        self.cfg, self.last_activity = cfg, time.monotonic()

    async def start(self):
        server = await asyncio.start_server(self._handle, "127.0.0.1", self.cfg["local_port"])
        log.info("forwarding 127.0.0.1:%s -> %s:%s", self.cfg["local_port"], self.cfg["host"], self.cfg["wda_port"])
        return server

    async def _pipe(self, reader, writer, request_side):
        try:
            while data := await reader.read(65536):
                if request_side:
                    self.last_activity = time.monotonic()
                writer.write(data)
                await writer.drain()
        except (OSError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def _handle(self, client_reader, client_writer):
        self.last_activity = time.monotonic()
        try:
            remote_reader, remote_writer = await asyncio.wait_for(
                asyncio.open_connection(self.cfg["host"], self.cfg["wda_port"]), timeout=10)
        except (OSError, asyncio.TimeoutError) as error:
            log.warning("forward connect failed: %s", error)
            client_writer.close()
            return
        await asyncio.gather(self._pipe(client_reader, remote_writer, True),
                             self._pipe(remote_reader, client_writer, False))


def shutdown_wda(cfg):
    with contextlib.suppress(Exception):
        urllib.request.urlopen(f"http://{cfg['host']}:{cfg['wda_port']}/wda/shutdown", timeout=5).close()


async def serve(cfg):
    """Owned by the plugin's `pua_setup start` job: forward, launch WDA if needed, stop when idle.

    Exit 0 after the idle timeout (WDA shut down); exit 1 when WDA cannot be launched or dies,
    so the plugin's normal status/start/recover flow takes over.
    """
    forward = Forward(cfg)
    idle = cfg["idle_minutes"] * 60
    task = None
    async with await forward.start():
        if not await asyncio.to_thread(wda_ready, cfg):
            try:
                await install(cfg, force=False)
            except Exception as error:  # the runner already on the phone still works
                log.warning("could not install the rebuilt runner; launching the installed one: %r", error)
            task = asyncio.create_task(launch(cfg))
            deadline = time.monotonic() + LAUNCH_GRACE_SECONDS
            while not await asyncio.to_thread(wda_ready, cfg):
                if task.done() or time.monotonic() > deadline:
                    if task.done() and not task.cancelled() and task.exception():
                        log.error("launch failed: %s", task.exception())
                    task.cancel()
                    log.error("WDA did not become ready (phone locked, Wi-Fi off, or UI automation not approved?)")
                    raise SystemExit(1)
                await asyncio.sleep(2)
        else:
            log.info("WDA already running; forwarding only")
        log.info("WDA ready; idle timeout %s min", cfg["idle_minutes"])
        failures = 0
        while True:
            await asyncio.sleep(CHECK_SECONDS)
            if idle and time.monotonic() - forward.last_activity > idle:
                log.info("idle for %s min; shutting WDA down", cfg["idle_minutes"])
                # Shut down first: cancelling the task kills the runner before it can put
                # the phone's keyboard settings back.
                await asyncio.to_thread(shutdown_wda, cfg)
                if task:
                    await asyncio.wait([task], timeout=SHUTDOWN_GRACE_SECONDS)
                    task.cancel()
                raise SystemExit(0)
            failures = 0 if await asyncio.to_thread(wda_ready, cfg) else failures + 1
            if failures >= 3:
                log.error("WDA stopped responding")
                raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("serve", "pair-usb", "probe", "install", "launch"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("pymobiledevice3", "asyncio", "pytcp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    os.umask(0o077)
    cfg = settings()
    action = {"serve": serve, "pair-usb": pair_usb, "probe": probe, "install": install, "launch": launch}[args.command]
    asyncio.run(action(cfg))


if __name__ == "__main__":
    main()
