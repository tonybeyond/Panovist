"""The Settings page: model, outlets and priorities by category."""

from __future__ import annotations

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ..context import Context
from ..views import local_path

OUTLETS_MAX = 20000
FOCUS_MAX = 5000


def register(app: FastAPI, ctx: Context) -> None:
    settings, db, text = ctx.settings, ctx.db, ctx.text
    guard, check_csrf, page = ctx.guard, ctx.check_csrf, ctx.page
    list_models, chosen_model = ctx.list_models, ctx.chosen_model

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request):
        guard(request)
        models, error = list_models()
        chosen = chosen_model()
        gone = bool(chosen) and chosen != settings.llm_model and models is not None and chosen not in models
        return page(
            request,
            "settings.html",
            models=models,
            error=error,
            chosen=chosen,
            current=settings.llm_model if gone else chosen or settings.llm_model,
            default=settings.llm_model,
            gone=gone,
            outlets=db.get_setting("outlets"),
            focus=db.get_setting("focus"),
        )

    @app.post("/settings/focus")
    def save_focus(request: Request, token: str = Form(""), focus: str = Form("")):
        guard(request)
        check_csrf(request, token)
        if len(focus) > FOCUS_MAX:
            raise HTTPException(status_code=400, detail=text["focus_bad"])
        db.set_setting("focus", focus)
        return RedirectResponse("/settings", status_code=303)

    @app.post("/settings/outlets")
    def save_outlets(request: Request, token: str = Form(""), outlets: str = Form("")):
        guard(request)
        check_csrf(request, token)
        if len(outlets) > OUTLETS_MAX:
            raise HTTPException(status_code=400, detail=text["outlets_bad"])
        db.set_setting("outlets", outlets)
        return RedirectResponse("/settings", status_code=303)

    @app.post("/settings")
    def save_settings(request: Request, token: str = Form(""), model: str = Form(""), back: str = Form("")):
        guard(request)
        check_csrf(request, token)
        model = model.strip()
        if model:  # the empty value means "back to the configured default"
            models, error = list_models(fresh=True)
            if models is None:
                raise HTTPException(status_code=503, detail=f"{text['settings_unavailable']} {error}")
            if model not in models:
                raise HTTPException(status_code=400, detail=text["settings_bad"])
        db.set_setting("llm_model", model)
        return RedirectResponse(local_path(back) or "/settings", status_code=303)
