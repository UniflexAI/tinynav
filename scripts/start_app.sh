#!/bin/bash

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-80}"
TINYNAV_DB_PATH="${TINYNAV_DB_PATH:-/tinynav/tinynav_db}"

# Explicit session settings also work when a tmux server is already running.
planner_env=(-e "TINYNAV_PLANNER=${TINYNAV_PLANNER:-dwa}")
if [[ -n "${ROBOT_TYPE:-}" ]]; then
  planner_env+=(-e "ROBOT_TYPE=$ROBOT_TYPE")
fi
if [[ -n "${TINYNAV_EGO_BINARY:-}" ]]; then
  planner_env+=(-e "TINYNAV_EGO_BINARY=$TINYNAV_EGO_BINARY")
fi

tmux new-session -s app "${planner_env[@]}" \; \
  split-window -h \; \
  select-pane -t 0 \; send-keys "cd /tinynav && TINYNAV_DB_PATH=$TINYNAV_DB_PATH uvicorn app.backend.main:app --host 0.0.0.0 --port $BACKEND_PORT" C-m \; \
  select-pane -t 1 \; send-keys "python -m http.server $FRONTEND_PORT --directory /tinynav/app/frontend/build/web" C-m
