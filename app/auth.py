"""
Authentification minimale (HTTP Basic) pour protéger le chat, le dashboard et l'API
avant qu'ils ne soient exposés à des documents d'entreprise réels. Volontairement
simple : un seul compte partagé, pas de gestion de permissions par département (cf.
"Prochaines étapes" du README) — mais mieux que rien d'authentifié du tout.

Désactivée par défaut (ADMIN_PASSWORD vide dans .env) pour ne pas gêner le développement
local ; dès qu'un mot de passe est configuré, toutes les routes qui déclarent cette
dépendance l'exigent.
"""
import hashlib
import hmac
import secrets

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from app.config import settings

_security = HTTPBasic(auto_error=False)
_CHAT_COOKIE = "chat_session"
_ADMIN_COOKIE = "admin_session"
_SESSION_MAX_AGE = 8 * 60 * 60


def _is_valid(username: str, password: str, expected_username: str, expected_password: str) -> bool:
    return bool(
        username
        and password
        and secrets.compare_digest(username, expected_username)
        and secrets.compare_digest(password, expected_password)
    )


def _has_cookie(request: Request, cookie_name: str) -> bool:
    value = request.cookies.get(cookie_name, "")
    role, separator, signature = value.partition(".")
    if not separator or role not in {"user", "admin"} or not signature:
        return False
    expected = hmac.new(
        settings.session_secret.encode("utf-8"),
        role.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(signature, expected)


def _session_value(role: str) -> str:
    signature = hmac.new(
        settings.session_secret.encode("utf-8"),
        role.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{role}.{signature}"


def session_role(request: Request) -> str | None:
    if _has_cookie(request, _ADMIN_COOKIE):
        return "admin"
    if _has_cookie(request, _CHAT_COOKIE):
        return "user"
    return None


def _configure_auth_error() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="Authentification requise",
        headers={"WWW-Authenticate": "Basic"},
    )


def set_session(response: Response, username: str) -> None:
    response.delete_cookie(_CHAT_COOKIE)
    response.delete_cookie(_ADMIN_COOKIE)
    if username == settings.chat_username:
        response.set_cookie(
            _CHAT_COOKIE,
            _session_value("user"),
            httponly=True,
            secure=settings.session_cookie_secure,
            samesite="lax",
            max_age=_SESSION_MAX_AGE,
        )
    elif username == settings.admin_username:
        response.set_cookie(
            _ADMIN_COOKIE,
            _session_value("admin"),
            httponly=True,
            secure=settings.session_cookie_secure,
            samesite="lax",
            max_age=_SESSION_MAX_AGE,
        )


def clear_sessions(response: Response) -> None:
    response.delete_cookie(_CHAT_COOKIE)
    response.delete_cookie(_ADMIN_COOKIE)


def authenticate_login(username: str, password: str) -> str | None:
    if _is_valid(username, password, settings.chat_username, settings.chat_password):
        return "/chat"
    if _is_valid(username, password, settings.admin_username, settings.admin_password):
        return "/dashboard"
    return None


def verify_chat_credentials(
    request: Request,
    credentials: HTTPBasicCredentials | None = Depends(_security),
) -> None:
    if _has_cookie(request, _CHAT_COOKIE) or _has_cookie(request, _ADMIN_COOKIE):
        return

    valid = credentials is not None and _is_valid(
        credentials.username,
        credentials.password,
        settings.chat_username,
        settings.chat_password,
    )
    if not valid:
        raise _configure_auth_error()


def verify_admin_credentials(
    request: Request,
    credentials: HTTPBasicCredentials | None = Depends(_security),
) -> None:
    if _has_cookie(request, _ADMIN_COOKIE):
        return

    valid = credentials is not None and _is_valid(
        credentials.username,
        credentials.password,
        settings.admin_username,
        settings.admin_password,
    )
    if not valid:
        raise _configure_auth_error()


def verify_credentials(request: Request, credentials: HTTPBasicCredentials | None = Depends(_security)) -> None:
    if _has_cookie(request, _CHAT_COOKIE) or _has_cookie(request, _ADMIN_COOKIE):
        return

    valid = credentials is not None and (
        _is_valid(credentials.username, credentials.password, settings.chat_username, settings.chat_password)
        or _is_valid(credentials.username, credentials.password, settings.admin_username, settings.admin_password)
    )
    if not valid:
        raise _configure_auth_error()
