from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from app.api.routes import router
from app.api.admin import router as admin_router
from app.auth import (
    authenticate_login,
    clear_sessions,
    set_session,
    session_role,
    verify_admin_credentials,
    verify_chat_credentials,
    verify_credentials,
)

app = FastAPI(
    title="Agent IA d'Entreprise — Bourse de Casablanca",
    description="RAG + Knowledge Graph (Neo4j) + routing LangGraph sur les documents internes.",
    version="1.0.0",
)

app.include_router(router)
app.include_router(admin_router)

STATIC_DIR = Path(__file__).parent / "static"

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def preload_retrieval_models():
    """Load local retrieval models before the first user request."""
    from app.ingestion.embedder import get_embedding_model
    from app.retrieval.retriever import _get_re_ranker

    get_embedding_model()
    _get_re_ranker()


@app.get("/")
def root():
    return RedirectResponse("/login")


@app.get("/login")
def login_page():
    return FileResponse(STATIC_DIR / "login.html")


@app.post("/login")
async def login(request: Request):
    form = await request.form()
    username = (form.get("username") or "").strip()
    password = (form.get("password") or "").strip()
    target = authenticate_login(username, password)
    if not target:
        raise HTTPException(status_code=401, detail="Identifiants invalides")

    response = RedirectResponse(target, status_code=303)
    set_session(response, username)
    return response


@app.get("/logout")
def logout():
    response = RedirectResponse("/login", status_code=303)
    clear_sessions(response)
    return response


@app.get("/session", dependencies=[Depends(verify_credentials)])
def session_info(request: Request):
    return {"role": session_role(request) or "user"}


@app.get("/chat")
def chat_ui(request: Request):
    if session_role(request) is None:
        return RedirectResponse("/login?next=/chat", status_code=303)
    return FileResponse(STATIC_DIR / "chat.html")


@app.get("/dashboard")
def dashboard_ui(request: Request):
    if session_role(request) != "admin":
        return RedirectResponse("/login?next=/dashboard", status_code=303)
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.get("/admin/upload-ui")
def upload_ui(request: Request):
    if session_role(request) != "admin":
        return RedirectResponse("/login?next=/admin/upload-ui", status_code=303)
    return FileResponse(STATIC_DIR / "upload.html")



