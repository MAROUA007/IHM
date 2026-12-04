def register_blueprints(app):
    from app.routes.main import bp as main_bp
    from app.routes.import_routes import bp as import_bp
    from app.routes.visualisation_routes import bp as visualisation_bp
    from app.routes.preprocessing_routes import bp as preprocessing_bp
    from app.routes.classification_routes import bp as classification_bp
    from app.routes.evaluation_routes import bp as evaluation_bp
    from app.routes.prediction_routes import bp as prediction_bp
    from app.routes.ai_assistant_routes import bp as assistant_bp

    for bp in (main_bp, import_bp, visualisation_bp, preprocessing_bp,
               classification_bp, evaluation_bp, prediction_bp, assistant_bp):
        app.register_blueprint(bp)
