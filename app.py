"""
app.py
Flask 主程序入口
负责：应用工厂、扩展初始化、蓝图注册
"""

from flask import Flask
from flask_login import LoginManager
from web.models import db, User
import config


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    # ── 基础配置 ──────────────────────────────────────────
    app.config["SECRET_KEY"]                  = config.FLASK_SECRET_KEY
    app.config["SQLALCHEMY_DATABASE_URI"]     = config.SQLALCHEMY_DATABASE_URI
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = config.SQLALCHEMY_TRACK_MODIFICATIONS

    # ── 扩展初始化 ────────────────────────────────────────
    db.init_app(app)

    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view         = "auth.login"
    login_manager.login_message      = "请先登录后再使用预测功能"
    login_manager.login_message_category = "warning"

    @login_manager.user_loader
    def load_user(user_id: str):
        return User.query.get(int(user_id))

    # ── 蓝图注册 ──────────────────────────────────────────
    from web.auth   import auth_bp
    from web.routes import main_bp
    app.register_blueprint(auth_bp, url_prefix="/auth")
    app.register_blueprint(main_bp, url_prefix="/")



    return app


if __name__ == "__main__":
    app = create_app()
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )
