"""
web/auth.py
用户注册 / 登录 / 登出路由
使用 Flask-Login 管理会话
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify
from flask_login import login_user, logout_user, login_required, current_user
from web.models import db, User

auth_bp = Blueprint("auth", __name__)


# ══════════════════════════════════════════════════
# 注册
# ══════════════════════════════════════════════════

@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.index"))

    if request.method == "POST":
        data     = request.get_json(silent=True) or request.form
        username = (data.get("username") or "").strip()
        password = (data.get("password") or "").strip()

        # 校验
        if not username or not password:
            return _respond(request, False, "用户名和密码不能为空", 400)
        if len(username) < 3 or len(username) > 32:
            return _respond(request, False, "用户名长度须在 3~32 个字符之间", 400)
        if len(password) < 6:
            return _respond(request, False, "密码不能少于 6 位", 400)
        if User.query.filter_by(username=username).first():
            return _respond(request, False, "该用户名已被注册", 409)

        # 创建用户
        user = User(username=username)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        login_user(user)
        return _respond(request, True, "注册成功", 201,
                        redirect_url=url_for("main.index"))

    return render_template("auth/register.html")


# ══════════════════════════════════════════════════
# 登录
# ══════════════════════════════════════════════════

@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.index"))

    if request.method == "POST":
        data     = request.get_json(silent=True) or request.form
        username = (data.get("username") or "").strip()
        password = (data.get("password") or "").strip()

        user = User.query.filter_by(username=username).first()
        if not user or not user.check_password(password):
            return _respond(request, False, "用户名或密码错误", 401)

        login_user(user, remember=True)
        return _respond(request, True, "登录成功", 200,
                        redirect_url=url_for("main.index"))

    return render_template("auth/login.html")


# ══════════════════════════════════════════════════
# 登出
# ══════════════════════════════════════════════════

@auth_bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("已退出登录", "info")
    return redirect(url_for("auth.login"))


# ══════════════════════════════════════════════════
# 辅助：根据请求类型返回 JSON 或页面跳转
# ══════════════════════════════════════════════════

def _respond(req, ok: bool, message: str, status: int, redirect_url: str = None):
    """
    AJAX 请求（Vue3 fetch）→ 返回 JSON
    普通表单提交         → flash + redirect
    参数名用 redirect_url 避免与 Flask 的 redirect 函数冲突
    """
    if req.is_json or req.headers.get("X-Requested-With") == "XMLHttpRequest":
        body = {"ok": ok, "message": message}
        if redirect_url:
            body["redirect"] = redirect_url
        return jsonify(body), status
    else:
        if ok:
            flash(message, "success")
            return redirect(redirect_url or url_for("main.index"))
        else:
            flash(message, "danger")
            return redirect(req.url)
