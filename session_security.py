"""Keep Gradio's HTTP fallback credentials out of authenticated sessions."""

from starlette.types import ASGIApp, Message, Receive, Scope, Send


class SecureSessionCookies:
    """Gradio 6.20 issues and accepts a second copy of the login token."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        # Ignore existing fallback cookies too, including in repeated headers.
        headers = []
        for name, value in scope["headers"]:
            if name == b"cookie":
                value = b";".join(
                    part for part in value.split(b";")
                    if not part.lstrip().startswith(b"access-token-unsecure-")
                )
            headers.append((name, value))

        async def send_secure(message: Message):
            if message["type"] == "http.response.start":
                outgoing = []
                for name, value in message["headers"]:
                    if name == b"set-cookie" and value.startswith(b"access-token-"):
                        if value.startswith(b"access-token-unsecure-"):
                            continue
                        # Keep Gradio's token, path and logout expiry intact.
                        parts = [
                            part for part in value.split(b";")
                            if part.strip().lower().partition(b"=")[0]
                            not in (b"secure", b"httponly", b"samesite")
                        ]
                        value = b";".join(parts) + b"; Secure; HttpOnly; SameSite=Lax"
                    outgoing.append((name, value))
                message = {**message, "headers": outgoing}
            await send(message)

        await self.app({**scope, "headers": headers}, receive, send_secure)
