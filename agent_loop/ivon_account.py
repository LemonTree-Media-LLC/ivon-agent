# AI_OWNED
"""The Ivon account: browser sign-in, the saved token, and the model gateway it opens.

Ivon asks its backend for a one-time code, the user approves it on ivon.ai after Google sign-in, and the backend
releases a token for this device. Model requests then go to the backend's gateway with that token, and nothing else
gets it: no MCP server and no tool. The key of the model server itself stays on the backend.
"""

import json
import os
import socket
import sys
import threading
import time
from urllib.parse import urlsplit, urlunsplit
import webbrowser

try:
    import httpx2 as httpx
except ModuleNotFoundError:
    import httpx

API_URL = "https://api.ivon.ai"
FORMER_GATEWAY = "https://lemontree-media-llc--ivon-app-mcp-app.modal.run/v1"  # in sessions saved before 0.3.0
PROFILE = "https://ivon.ai/profile"
ENDED = "Your Ivon sign-in has ended; run ivon login"
SAVED = "credentials.json"
LOOPBACK = ("localhost", "127.0.0.1", "::1")
SIGN_OUT_S = 5  # for the server's whole answer; httpx limits each read on its own
SERVICE = "Ivon's service"  # in a saved session instead of the address, which may change
RUNNER = False  # the launcher sets it for `ivon runner`, where Qwen 4 runs as the signed-in account
CONNECTED = None  # the account whose token this process uses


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


def stored() -> dict | None:
    """The saved sign-in, whichever backend issued it, or None."""
    try:
        value = json.loads(saved_file().read_text(encoding="utf-8"))
        if (isinstance(value, dict) and isinstance(value.get("api_token"), str) and value["api_token"].startswith("ivon_")
                and isinstance(value.get("api_url"), str) and api_url({"IVON_API_URL": value["api_url"]}) == value["api_url"]):
            return value
    except (ImportError, OSError, ValueError):
        pass
    return None


def load(env=None) -> dict | None:
    """The saved account, or None. A token is only ever sent to the backend that issued it."""
    account = stored()
    try:
        return account if account and account["api_url"] == api_url(env) else None
    except ValueError:
        return None


def save(token: str, email: str, env=None) -> dict:
    from ivon.cli import write_config
    account = {"api_token": token, "email": email, "api_url": api_url(env)}
    write_config(saved_file(), json.dumps(account, indent=2) + "\n")  # a new private file replaces the old one
    saved_file().chmod(0o600)
    return account


def revoke(account: dict, http=None) -> str:
    """End a sign-in at the backend that issued it. Returns what the user must still know, or ''."""
    answers = []

    def ask():
        try:
            response = (http or httpx).post(account["api_url"] + "/cli/auth/logout", timeout=SIGN_OUT_S, follow_redirects=False,
                                            headers={"Authorization": f"Bearer {account['api_token']}"})
            answers.append(response.json() if response.status_code == 200 else None)
        except (httpx.HTTPError, ValueError):
            pass
    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    asking.join(SIGN_OUT_S)
    body = answers[0] if answers else None
    if not isinstance(body, dict) or "revoked" not in body:
        return f"The server did not confirm that the sign-in ended. You can end it at {PROFILE}."
    if body.get("reason") == "account_token":
        return f"Its token belongs to your account and other apps may use it, so it stays valid until you replace it at {PROFILE}."
    return ""


def sign_out(http=None) -> str | None:
    """Delete the saved sign-in, then end it at the backend. Returns what to tell the user, or None without one."""
    account = stored()
    try:
        saved_file().unlink()
    except FileNotFoundError:
        return None
    return f"Signed out. {revoke(account, http) if account else ''}".rstrip()


def connect(account: dict, env=None) -> None:
    """Send this process's Qwen requests to the gateway as the account."""
    global CONNECTED
    env = os.environ if env is None else env
    env["QWEN_BASE_URL"], env["QWEN_API_KEY"] = gateway(env), account["api_token"]
    CONNECTED = account


def is_connected(account: dict) -> bool:
    """Whether a saved sign-in is the one in use, or a newer one of the same account."""
    return account["api_token"] == CONNECTED["api_token"] or bool(account.get("email")) and account["email"] == CONNECTED.get("email")


def follow_sign_in() -> None:
    """Take the new token when the connected account has signed in again elsewhere, which ended the one in use."""
    if CONNECTED and in_use() and os.environ.get("QWEN_API_KEY") == CONNECTED["api_token"]:
        account = load()
        if account and account != CONNECTED and is_connected(account):
            connect(account)


def runner_account() -> dict:
    """The sign-in for a request of `ivon runner`. A job stays with the account it started with."""
    global CONNECTED
    account = load()
    if account is None:
        raise ValueError("not signed in; run ivon login")
    if CONNECTED and not is_connected(account):
        raise ValueError(ENDED)
    CONNECTED = account
    return account


def connect_for(providers, *, ask: bool) -> None:
    """Connect the account when one of these providers is Ivon's own service, signing in first where the user can be asked."""
    if "qwen" in providers and required():
        account = load()
        if account is None:
            if not ask:
                raise ValueError("not signed in; run ivon login")
            print("Welcome to Ivon. Sign in to start: your Ivon account runs Qwen 4, Ivon's own model.\n"
                  "To use your own provider key or Qwen server instead, press Ctrl-C and start Ivon with --provider or "
                  "--qwen-base-url. Neither needs an account.\n", flush=True)
            account = sign_in()
        connect(account)


def in_use(env=None) -> bool:
    """Whether Qwen requests go to Ivon's own model service."""
    url = named_server(env)
    return RUNNER and bool(gateway(env)) if url is None else is_gateway(url, env)


def is_service(url: str) -> bool:
    """Whether an address is the model service of Ivon itself, not of a backend that IVON_API_URL names."""
    return url == gateway({})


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


def device_label() -> str:
    return f"Ivon on {socket.gethostname().partition('.')[0]}"[:64]


def open_browser(link: str) -> None:
    """Open the link in a window. A browser that would take over the terminal is left alone: the link is on screen."""
    browser = webbrowser.get()
    if os.path.basename(getattr(browser, "name", "")) not in ("www-browser", "links", "elinks", "lynx", "w3m"):
        browser.open(link)


def said_by(response) -> str:
    """The backend's own sentence about a refusal, or ''."""
    try:
        text = response.json().get("error_description")
    except (AttributeError, ValueError):
        return ""
    return "".join(c for c in text if c.isprintable())[:300].strip() if isinstance(text, str) else ""


def sign_in(say=None, browse=open_browser, sleep=time.sleep, http=None, env=None) -> dict:
    """Run the device flow to the end and save the account. Raises OSError when it cannot finish."""
    say = say or (lambda text: print(text, flush=True))  # the link must show at once, also through a pipe
    base, label, earlier = api_url(env), device_label(), stored()
    client = http or httpx.Client(timeout=20, follow_redirects=False)
    try:
        response = None
        try:
            response = client.post(base + "/cli/auth/device/start", json={"device_label": label})
            start = response.json() if response.status_code == 200 else None
            link, code, device = start["verification_uri_complete"], start["user_code"], start["device_code"]
            wait, deadline = max(1, int(start.get("interval", 3))), time.monotonic() + int(start.get("expires_in", 600))
            if urlsplit(link).scheme != "https" and urlsplit(link).hostname not in LOOPBACK:
                raise ValueError(link)
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            raise OSError(said_by(response) or "could not start the Ivon sign-in; check the network and try again") from None
        say("Sign in to Ivon with your Google account, in a browser on this or any other device.\n")
        say(f"  Open  {link}")
        say(f"  Code  {code}\n")
        say(f"Ivon sends the name \"{label}\", so that you can recognize this device in your account.")

        def show():
            try:
                browse(link)
            except Exception:
                pass  # the link is on screen
        opening = threading.Thread(target=show, daemon=True)
        opening.start()
        opening.join(1)  # some browsers return only when they are closed
        say("Waiting for you to approve in the browser. Ctrl-C cancels.")
        while True:
            sleep(wait)
            try:
                response = client.get(base + "/cli/auth/device/poll", params={"device_code": device})
                body = response.json()
            except (httpx.HTTPError, ValueError):
                response, body = None, {}  # one lost poll is not the end of the sign-in
            body = body if isinstance(body, dict) else {}
            if response is not None and response.status_code == 200 and str(body.get("api_token", "")).startswith("ivon_"):
                account = save(body["api_token"], body.get("email") or "", env)
                say(f"Signed in as {account['email'] or 'your Ivon account'}.")
                if earlier and earlier["api_token"] != account["api_token"] and (left := revoke(earlier, http)):
                    say(f"About the earlier sign-in on this device: {left}")
                return account
            reason = body.get("error")
            if reason == "slow_down":
                wait += 5
            elif reason == "denied":
                raise OSError(said_by(response) or "the sign-in was declined")
            elif reason in ("expired", "already_consumed", "invalid_device_code", "token_missing"):
                raise OSError("the sign-in code expired; run ivon login again" if reason == "expired" else
                              "the sign-in could not be completed; run ivon login again")
            if time.monotonic() > deadline:
                raise OSError("the sign-in code expired; run ivon login again")
    finally:
        if http is None:
            client.close()
