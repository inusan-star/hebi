import json
import logging
import socket

from flask import Flask, request
from werkzeug.serving import WSGIRequestHandler

from hisss import ACTION_TO_STR

from hebi.agents.base import BaseAgent


class LowLatencyRequestHandler(WSGIRequestHandler):
    """Custom request handler."""

    def handle(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        super().handle()


def start_server(agent: BaseAgent, port: int):
    """Initialize and run the Battlesnake Flask server."""
    if port is None:
        raise ValueError("Please select your port.")

    app = Flask("Battlesnake")

    @app.get("/")
    def on_info():
        """Handle info request."""
        data = {
            "author": agent.get_author(),
            "color": agent.get_color(),
        }

        data = {k: v for k, v in data.items() if v is not None}

        if "kilab" in request.args:
            name = agent.get_name()
            data["name"] = name if name else "Base"

        return data

    @app.post("/start")
    def on_start():
        """Handle game start."""
        data = request.get_json()
        state_json = json.dumps(data)
        agent.start(state_json)

        print("🐍 START 🐍")

        return "ok"

    @app.post("/move")
    def on_move():
        """Handle move request."""
        data = request.get_json()
        state_json = json.dumps(data)
        action_index = agent.move(state_json)

        return {"move": ACTION_TO_STR[action_index]}

    @app.post("/end")
    def on_end():
        """Handle game end."""
        data = request.get_json()
        state_json = json.dumps(data)
        agent.end(state_json)

        print("🐍 END 🐍")

        return "ok"

    host = "0.0.0.0"

    logging.getLogger("werkzeug").setLevel(logging.ERROR)

    print("🐍🐍🐍 Battlesnake Blackout Competition @ CoG 2026 🐍🐍🐍")

    app.run(host=host, port=port, request_handler=LowLatencyRequestHandler)
