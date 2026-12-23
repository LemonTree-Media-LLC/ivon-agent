# AI_OWNED
"""The Ivon account: browser sign-in, the saved token, and the model gateway it opens.

The sign-in is the device flow of the ivon backend (LemonTree-Media-LLC/ivon, backend/ivon_meta_ads/cli_auth.py):
Ivon asks for a one-time code, the user approves it on ivon.ai after Google sign-in, and the backend releases the
account's API token from `ivon_users`. Model requests then go to the backend's gateway with that token; the key of
the model server itself stays on the backend.
"""

import json
import os
import sys
import time
from urllib.parse import urlsplit, urlunsplit
import webbrowser

try:
    import httpx2 as httpx
except ModuleNotFoundError:
    import httpx

API_URL = "https://lemontree-media-llc--ivon-app-mcp-app.modal.run"
SAVED = "credentials.json"
LOOPBACK = ("localhost", "127.0.0.1", "::1")
RUNNER = False  # the launcher sets it for `ivon runner`, where Qwen 4 runs as the signed-in account


def api_url(env=None) -> str:
    """The ivon backend. IVON_API_URL may name another, over HTTPS or on this machine only."""
    env = os.environ if env is None else env
    url = env.get("IVON_API_URL", API_URL).rstrip("/")
    parts = urlsplit(url)
    if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment or not (
            parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOOPBACK)):
        raise ValueError("IVON_API_URL needs an HTTPS URL, or an HTTP one on this machine")
    return url


def gateway(env=None) -> str:
    return api_url(env) + "/v1"


def server_parts(url: str):
    """The URL's parts, or None when no request could reach a server through it."""
    try:
        parts = urlsplit(url)
        return parts if parts.scheme in ("http", "https") and parts.hostname and parts.port != 0 else None
    except ValueError:
        return None


def named_address(name: str, env=None) -> str | None:
    """The address a *_BASE_URL variable names, or None when it is unset.
    One that cannot be used raises: it must never turn into a request to the default address."""
    url = (os.environ if env is None else env).get(name)
    if url is None:
        return None
    qwen = name == "QWEN_BASE_URL"
    if not url.strip():
        raise ValueError(f"{name} is empty; " + ("set it to your Qwen server, or unset it to use Ivon's service" if qwen
                                                 else "set it to an address, or unset it to use the provider's own"))
    if server_parts(url) is None:
        raise ValueError(f"{name} needs an HTTP(S) URL" + (", such as http://localhost:9000/v1" if qwen else ""))
    return url.rstrip("/")


def named_server(env=None) -> str | None:
    """The Qwen server the user chose, or None when nobody chose one."""
    return named_address("QWEN_BASE_URL", env)


def without_login(url: str) -> str:
    """The address without a user name, password, query or fragment, which may hold a secret."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path.rstrip("/"), "", ""))


def key_of(variable: str) -> str:
    """The variable with the key for the server that a *_BASE_URL variable names."""
    return variable.replace("_BASE_URL", "_API_KEY")


def same_server(one: str, other: str) -> bool:
    return bool(server_parts(one) and server_parts(other)) and without_login(one) == without_login(other)


def own_keys(values: dict[str, str]) -> dict[str, str]:
    """`values` of a settings file, less each key that belongs to an address the environment replaces with another one."""
    replaced = {key_of(name) for name, url in values.items()
                if name.endswith("_BASE_URL") and url and os.environ.get(name) and not same_server(url, os.environ[name])}
    return {name: value for name, value in values.items() if name not in replaced}


def flagged_server(url: str) -> dict[str, str]:
    """What --qwen-base-url sets. A key that was given for another server stays behind."""
    given = os.environ.get("QWEN_BASE_URL", "").strip()
    if not given or not os.environ.get("QWEN_API_KEY") or same_server(given, url):
        return {"QWEN_BASE_URL": url}
    owner = without_login(given) if server_parts(given) else "another address"
    print(f"ivon: QWEN_API_KEY was given for {owner}, so it is not sent to {url}; "
          f"set QWEN_BASE_URL={url} and its key together if it needs one", file=sys.stderr, flush=True)
    return {"QWEN_BASE_URL": url, "QWEN_API_KEY": ""}


def check_server_flag(url: str | None, *providers) -> None:
    if url is not None and "qwen" not in providers:
        raise ValueError(f"--qwen-base-url names a Qwen server and this run uses {providers[0]}; add --provider qwen")


def is_gateway(url: str, env=None) -> bool:
    """Whether a named server is Ivon's own. A broken IVON_API_URL is no concern of any other server."""
    try:
        return url == gateway(env)
    except ValueError:
        return False


def required(env=None) -> bool:
    """Ivon's own model service needs an account. A Qwen server the user names does not."""
    url = named_server(env)
    return bool(gateway(env)) if url is None else is_gateway(url, env)


def saved_file():
    from ivon.cli import config_dir
    return config_dir() / SAVED


def load(env=None) -> dict | None:
    """The saved account, or None. A token is only ever sent to the backend that issued it."""
    try:
        value = json.loads(saved_file().read_text(encoding="utf-8"))
        if (isinstance(value, dict) and isinstance(value.get("api_token"), str) and value["api_token"].startswith("ivon_")
                and value.get("api_url") == api_url(env)):
            return value
    except (ImportError, OSError, ValueError):
        pass
    return None


def save(token: str, email: str, env=None) -> dict:
    from ivon.cli import write_config
    account = {"api_token": token, "email": email, "api_url": api_url(env)}
    write_config(saved_file(), json.dumps(account, indent=2) + "\n")  # a new private file replaces the old one
    saved_file().chmod(0o600)
    return account


def forget() -> bool:
    try:
        saved_file().unlink()
        return True
    except OSError:
        return False


def connect(account: dict, env=None) -> None:
    """Send this process's Qwen requests to the gateway as the account."""
    env = os.environ if env is None else env
    env["QWEN_BASE_URL"], env["QWEN_API_KEY"] = gateway(env), account["api_token"]


def connect_for(providers, *, ask: bool) -> None:
    """Connect the account when one of these providers is Ivon's own service, signing in first where the user can be asked."""
    if "qwen" in providers and required():
        account = load()
        if account is None:
            if not ask:
                raise ValueError("not signed in; run ivon login")
            account = sign_in()
        connect(account)


def in_use(env=None) -> bool:
    """Whether Qwen requests go to Ivon's own model service."""
    url = named_server(env)
    return RUNNER and bool(gateway(env)) if url is None else is_gateway(url, env)


def runner_needs_account(env=None) -> bool:
    """`ivon runner` asks Ivon's service as the signed-in account, unless its caller brings a token for it.
    The account's token goes to the model client and never into the environment, which MCP servers inherit."""
    env = os.environ if env is None else env
    return in_use(env) and RUNNER and not (env.get("QWEN_BASE_URL") and env.get("QWEN_API_KEY"))


def active(env=None) -> str:
    """Who the model requests run as: the account's email, or '' on a server the user named."""
    env = os.environ if env is None else env
    account = load(env) if is_gateway(env.get("QWEN_BASE_URL", "").rstrip("/"), env) else None
    return (account.get("email") or "signed in") if account else ""


def sign_in(say=None, browse=webbrowser.open, sleep=time.sleep, http=None, env=None) -> dict:
    """Run the device flow to the end and save the account. Raises OSError when it cannot finish."""
    say = say or (lambda text: print(text, flush=True))  # the link must show at once, also through a pipe
    base = api_url(env)
    client = http or httpx.Client(timeout=20, follow_redirects=False)
    try:
        try:
            response = client.post(base + "/cli/auth/device/start")
            start = response.json() if response.status_code == 200 else None
            link, code, device = start["verification_uri_complete"], start["user_code"], start["device_code"]
            wait, deadline = max(1, int(start.get("interval", 3))), time.monotonic() + int(start.get("expires_in", 600))
            if urlsplit(link).scheme != "https" and urlsplit(link).hostname not in LOOPBACK:
                raise ValueError(link)
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            raise OSError("could not start the Ivon sign-in; check the network and try again") from None
        say("Sign in to Ivon with your Google account.\n")
        say(f"  Open  {link}")
        say(f"  Code  {code}\n")
        try:
            browse(link)
        except Exception:
            pass  # the link is on screen
        say("Waiting for you to approve in the browser. Ctrl-C cancels.")
        while True:
            sleep(wait)
            try:
                response = client.get(base + "/cli/auth/device/poll", params={"device_code": device})
                body = response.json()
            except (httpx.HTTPError, ValueError):
                response, body = None, {}  # one lost poll is not the end of the sign-in
            if response is not None and response.status_code == 200 and str(body.get("api_token", "")).startswith("ivon_"):
                account = save(body["api_token"], body.get("email") or "", env)
                say(f"Signed in as {account['email'] or 'your Ivon account'}.")
                return account
            reason = body.get("error") if isinstance(body, dict) else None
            if reason in ("denied", "expired", "already_consumed", "invalid_device_code", "token_missing"):
                raise OSError({"denied": "the sign-in was declined", "expired": "the sign-in code expired; run ivon login again"}
                              .get(reason, "the sign-in could not be completed; run ivon login again"))
            if time.monotonic() > deadline:
                raise OSError("the sign-in code expired; run ivon login again")
    finally:
        if http is None:
            client.close()
