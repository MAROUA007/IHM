from flask import Flask


def create_app():
    app = Flask(__name__)
    app.config.from_object("config.Config")

    from app.routes import register_blueprints
    register_blueprints(app)

    @app.context_processor
    def inject_dataset():
        """Rend `dataset` disponible dans tous les templates."""
        from app.session_store import get_state
        state = get_state()
        df = state["df"]
        if df is None:
            return {"dataset": None}
        return {"dataset": {"filename": state["filename"],
                            "rows": df.shape[0], "cols": df.shape[1]}}

    return app
