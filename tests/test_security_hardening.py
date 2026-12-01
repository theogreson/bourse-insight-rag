import asyncio
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

import app.api.admin as admin
import app.auth as auth
from app.config import settings


def test_forged_session_cookie_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "session_secret", "test-secret")
    request = SimpleNamespace(cookies={"chat_session": "true"})

    assert auth._has_cookie(request, "chat_session") is False


def test_signed_session_cookie_is_accepted(monkeypatch):
    monkeypatch.setattr(settings, "session_secret", "test-secret")
    request = SimpleNamespace(cookies={"chat_session": auth._session_value("user")})

    assert auth._has_cookie(request, "chat_session") is True


def test_invalid_chat_credentials_raise(monkeypatch):
    monkeypatch.setattr(settings, "chat_username", "user")
    monkeypatch.setattr(settings, "chat_password", "password")
    request = SimpleNamespace(cookies={})

    with pytest.raises(HTTPException) as error:
        auth.verify_chat_credentials(request, None)

    assert error.value.status_code == 401


def test_upload_rejects_non_pdf_content(monkeypatch, tmp_path):
    monkeypatch.setattr(admin, "UPLOAD_DIR", tmp_path)
    upload = UploadFile(filename="report.pdf", file=BytesIO(b"not a pdf"))
    background_tasks = SimpleNamespace(add_task=lambda task: None)

    with pytest.raises(HTTPException) as error:
        asyncio.run(admin.upload_document(upload, background_tasks))

    assert error.value.status_code == 400
    assert not list(tmp_path.iterdir())


def test_upload_rejects_oversized_content(monkeypatch, tmp_path):
    monkeypatch.setattr(admin, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(settings, "max_upload_size_bytes", 4)
    upload = UploadFile(filename="report.pdf", file=BytesIO(b"%PDF-12345"))
    background_tasks = SimpleNamespace(add_task=lambda task: None)

    with pytest.raises(HTTPException) as error:
        asyncio.run(admin.upload_document(upload, background_tasks))

    assert error.value.status_code == 413
    assert not list(tmp_path.iterdir())
