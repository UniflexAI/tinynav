"""Native REST API; jobs keep model latency outside HTTP/ROS callbacks."""

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import Response

router = APIRouter(prefix="/llm", tags=["llm"])


def application(request):
    value = getattr(request.app.state, "llm", None)
    if value is None:
        raise HTTPException(503, "Native assistant is starting")
    return value


@router.get("/{path:path}")
def get(path: str, request: Request):
    app = application(request)
    try:
        if path == "config":
            return app.store.public()
        if path == "history":
            return {
                "messages": app.store.history(
                    request.query_params.get("session", "default")[:100]
                )
            }
        if path == "recovery":
            return app.robot.localization_status()
        if path == "mission":
            return app.engine.missions.public()
        if path == "goal":
            return app.robot.goal()
        if path == "observation":
            return app.robot.snapshot(False)
        if path == "camera":
            data = app.robot.jpeg()
            if data is None:
                raise HTTPException(503, "No fresh camera frame")
            return Response(data, media_type="image/jpeg")
        if path == "jobs":
            with app.engine.lock:
                return {
                    "jobs": [
                        app.engine.public(j)
                        for j in list(app.engine.jobs.values())[-30:]
                    ][::-1]
                }
        if path.startswith("jobs/"):
            return app.engine.get(path.split("/")[1])
        raise HTTPException(404, "Not found")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.post("/{path:path}")
def post(path: str, request: Request, body: dict = Body(default={})):
    app = application(request)
    try:
        if path == "recovery":
            import threading

            if body.get("op") == "cancel":
                app.robot.cancel_recovery()
                return app.robot.localization_status()
            obs = app.robot.snapshot(True)
            expected = body.get("operator_epoch")
            if expected is not None and expected != obs["localization"].get(
                "current_operator_epoch"
            ):
                raise ValueError("Operator epoch changed; stale recovery ignored")
            return app.robot.request_recovery(
                obs, threading.Event(), body.get("direction"), body.get("generation")
            )
        if path == "task/settings":
            return app.store.save_task_settings(body)
        if path == "profiles/save":
            return app.store.save_profile(body)
        if path == "profiles/select":
            return app.store.select(str(body.get("id", "")))
        if path == "profiles/delete":
            return app.store.delete(str(body.get("id", "")))
        if path == "messages":
            return app.engine.submit("assistant", body)
        if path == "connection/test":
            return app.engine.submit(
                "connection",
                {
                    "profile_id": body.get("profile_id"),
                    "text": "Reply with OK.",
                    "include_image": False,
                },
            )
        if path == "mission/cancel":
            return app.engine.cancel_mission()
        if path == "goal/cancel":
            app.robot.cancel_recovery()
            app.engine.missions.cancel("Target cancelled")
            return app.robot.cancel_goal()
        parts = path.split("/")
        if len(parts) == 3 and parts[0] == "jobs":
            return app.engine.control(parts[1], parts[2])
        raise HTTPException(404, "Not found")
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from None
