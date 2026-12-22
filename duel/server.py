"""Loopback-only site for two fixed local poetry models. No access to the judge."""
import asyncio
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import time

from aiohttp import web

from .pair import Pair, BASE

ROOT = BASE / "public"
PORT = 8792
STATIC = {
    "index.html": "text/html", "style.css": "text/css", "app.js": "text/javascript",
    "results.json": "application/json", "mark.svg": "image/svg+xml",
    "newsreader.woff2": "font/woff2", "newsreader-italic.woff2": "font/woff2",
    "dm-sans.woff2": "font/woff2", "newsreader-license.txt": "text/plain",
    "dm-sans-license.txt": "text/plain",
}


def error(message, status):
    return web.json_response({"error":message}, status=status)


@web.middleware
async def headers(request, handler):
    try:
        response = await handler(request)
    except web.HTTPException as exc:
        response = error("Request too large." if exc.status == 413 else "Unavailable.", exc.status)
    response.headers.update({
        "Content-Security-Policy": "default-src 'self'; object-src 'none'; frame-ancestors 'none'; "
                                   "base-uri 'none'; form-action 'self'; connect-src 'self'",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "public, max-age=86400" if request.path.endswith(".woff2") else "no-store",
        "X-Robots-Tag": "noindex, nofollow",
    })
    return response


async def static(request):
    name = request.match_info.get("name", "index.html")
    if name not in STATIC:
        raise web.HTTPNotFound()
    return web.Response(body=(ROOT/name).read_bytes(), content_type=STATIC[name])


def build_app():
    pair = Pair()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verse")
    slots = asyncio.Semaphore(4)
    budgets = OrderedDict()

    async def compose(request):
        if request.headers.get("Sec-Fetch-Site", "same-origin") not in {"same-origin", "none"}:
            return error("Open this site to write a poem.", 403)
        if request.content_type != "application/json" or request.headers.get("Content-Encoding"):
            return error("Send a plain JSON body.", 415)
        if slots.locked():
            return error("The poets are busy. Try again in a moment.", 429)
        peer = request.headers.get("CF-Connecting-IP", request.remote) or "local"
        now = time.monotonic()
        timestamps = budgets.setdefault(peer, deque())
        budgets.move_to_end(peer)
        while len(budgets) > 1024:
            budgets.popitem(last=False)
        while timestamps and now - timestamps[0] > 60:
            timestamps.popleft()
        if len(timestamps) >= 30:
            return error("Thirty turns in a minute. Give the poets a moment to catch up.", 429)
        timestamps.append(now)
        try:
            async with asyncio.timeout(6):
                body = json.loads(await request.read())
        except (ValueError, RecursionError, TimeoutError):
            return error("Send a short opening in JSON.", 400)
        if not isinstance(body, dict) or set(body) - {"prompt","target","warmth","lines","seed"}:
            return error("Invalid request fields.", 400)
        if slots.locked():
            return error("The poets are busy. Try again in a moment.", 429)
        args = (body.get("prompt"),body.get("seed", secrets.randbits(32)),
                body.get("target", "both"), body.get("warmth", 1.0),body.get("lines", 4))
        try:
            async with slots:
                result = await asyncio.get_running_loop().run_in_executor(pool, pair.reply, *args)
        except ValueError as exc:
            return error(str(exc), 400)
        except RuntimeError:
            return error("The model could not finish this line. Try a new opening.", 422)
        return web.json_response(result)

    async def health(_):
        return web.json_response({"online":True, "parameters":pair.sizes})

    async def cleanup(_):
        pool.shutdown(wait=True, cancel_futures=True)

    app = web.Application(client_max_size=2048, middlewares=[headers])
    app.on_cleanup.append(cleanup)
    app.router.add_get("/", static)
    app.router.add_get("/healthz", health)
    app.router.add_post("/api/compose", compose)
    app.router.add_get("/{name}", static)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), host="127.0.0.1", port=PORT, access_log=None, keepalive_timeout=12)
