# Operate on a running TinyNav graph

Use this profile when the Nano already has a camera, perception, planning and the
V8.1 observer. The monitor subscribes to existing ROS topics. It does not manage
the drivers, Unitree controller or planner. Use one backend on port 8000.

In the ROS container, source the ROS environment and run from the repository
root. Set VIEW_BIND to the Nano's private IP and TINYNAV_DB_PATH to the parent
of the existing map directory.

```sh
export TINYNAV_APP_ORIGIN="http://${VIEW_BIND}:8781"
python3 -m uvicorn app.backend.monitor:application --host "$VIEW_BIND" --port 8000
```

Build from app/frontend and serve the resulting build/web on the same Nano.

```sh
flutter build web --dart-define=TINYNAV_MONITOR=true
python3 -m http.server 8781 --bind "$VIEW_BIND" --directory build/web
```

Open the site root and choose Operate. The monitor build uses the host of the
page and opens Full View by default. The camera preview uses infra1. Full View
uses port 8777. A missing global localization does not disable local OCC.
Verify that /device/info advertises only monitor and that the ROS node
/tinynav_app_monitor has no motion publishers. The standard backend and the
default Flutter build retain the original control workflow.
