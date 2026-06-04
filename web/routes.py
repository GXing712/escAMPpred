"""
web/routes.py
主功能路由

  页面路由：
    GET  /           → 首页（预测入口）
    GET  /history    → 历史记录页

  API 路由：
    POST /api/predict        → 提交序列，推入 Celery 队列
    GET  /api/task/<id>      → 前端轮询任务状态
    GET  /api/history        → 历史记录列表（分页）
    GET  /api/export/<id>    → 导出单个任务结果为 CSV
"""

import csv
import io
import uuid
from flask import (
    Blueprint, render_template, request, jsonify,
    Response, stream_with_context,
)
from flask_login import login_required, current_user
from web.models import db, Task, TaskStatus
from model.predict import parse_fasta_text
import config

main_bp = Blueprint("main", __name__)


# ══════════════════════════════════════════════════
# 页面路由
# ══════════════════════════════════════════════════

@main_bp.route("/")
@login_required
def index():
    """首页：序列输入 + 预测结果展示（Vue3 SPA 入口）"""
    return render_template(
        "index.html",
        max_batch_size=config.MAX_BATCH_SIZE,      # 传给模板，避免硬编码
        poll_interval_ms=config.POLL_INTERVAL_MS,
    )


@main_bp.route("/history")
@login_required
def history():
    """历史记录页"""
    return render_template("history.html")


# ══════════════════════════════════════════════════
# API：提交预测任务
# ══════════════════════════════════════════════════

@main_bp.route("/api/predict", methods=["POST"])
@login_required
def submit_predict():
    """
    接收序列输入，推入 Celery 异步队列
    请求体（JSON）：{ "input": "<FASTA文本或单条序列>" }
    返回：        { "ok": true, "task_id": "uuid字符串" }
    """
    data = request.get_json(silent=True)
    if not data or not data.get("input", "").strip():
        return jsonify({"ok": False, "message": "请输入氨基酸序列"}), 400

    raw_input = data["input"].strip()
    sequences = parse_fasta_text(raw_input)

    if not sequences:
        return jsonify({"ok": False, "message": "未解析到有效序列"}), 400

    if len(sequences) > config.MAX_BATCH_SIZE:
        return jsonify({
            "ok": False,
            "message": f"单次最多提交 {config.MAX_BATCH_SIZE} 条序列，"
                       f"当前提交了 {len(sequences)} 条"
        }), 400

    for seq in sequences:
        if len(seq) > config.MAX_SEQUENCE_LENGTH:
            return jsonify({
                "ok": False,
                "message": f"序列长度超限（最大 {config.MAX_SEQUENCE_LENGTH} 个氨基酸）：{seq[:20]}…"
            }), 400

    # 写入数据库
    task_id = str(uuid.uuid4())
    task = Task(
        user_id    = current_user.id,
        task_id    = task_id,
        input_text = raw_input,
        seq_count  = len(sequences),
        status     = TaskStatus.PENDING,
    )
    db.session.add(task)
    db.session.commit()

    # 推入 Celery 队列
    from tasks import run_prediction
    run_prediction.apply_async(args=[task_id, sequences], task_id=task_id)

    return jsonify({"ok": True, "task_id": task_id}), 202


# ══════════════════════════════════════════════════
# API：轮询任务状态
# ══════════════════════════════════════════════════

@main_bp.route("/api/task/<task_id>")
@login_required
def get_task(task_id: str):
    """前端每 2 秒轮询一次，返回 Task.to_dict()"""
    task = Task.query.filter_by(
        task_id=task_id,
        user_id=current_user.id,    # 只能查自己的任务
    ).first()

    if not task:
        return jsonify({"ok": False, "message": "任务不存在"}), 404

    return jsonify({"ok": True, "task": task.to_dict()})


# ══════════════════════════════════════════════════
# API：历史记录（分页）
# ══════════════════════════════════════════════════

@main_bp.route("/api/history")
@login_required
def get_history():
    """
    返回当前用户的历史任务列表
    查询参数：page（默认1）、per_page（默认10，最大50）
    """
    page     = max(1,  request.args.get("page",     1,  type=int))
    per_page = min(50, request.args.get("per_page", 10, type=int))

    pagination = (
        Task.query
        .filter_by(user_id=current_user.id)
        .order_by(Task.created_at.desc())
        .paginate(page=page, per_page=per_page, error_out=False)
    )

    return jsonify({
        "ok":       True,
        "tasks":    [t.to_dict() for t in pagination.items],
        "total":    pagination.total,
        "pages":    pagination.pages,
        "page":     page,
        "per_page": per_page,
    })


# ══════════════════════════════════════════════════
# API：导出 CSV
# ══════════════════════════════════════════════════

@main_bp.route("/api/export/<task_id>")
@login_required
def export_result(task_id: str):
    """
    导出单个任务的预测结果为 CSV 文件
    列：sequence, label, probability, elapsed_ms
    在内存中生成，不写磁盘
    """
    task = Task.query.filter_by(
        task_id=task_id,
        user_id=current_user.id,
    ).first()

    if not task:
        return jsonify({"ok": False, "message": "任务不存在"}), 404
    if task.status != TaskStatus.DONE:
        return jsonify({"ok": False, "message": "任务尚未完成"}), 400

    results = task.get_result()

    def generate():
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["sequence", "label", "probability", "elapsed_ms"])
        for row in results:
            writer.writerow([
                row.get("sequence",    ""),
                row.get("label",       ""),
                row.get("probability", ""),
                row.get("elapsed_ms",  ""),
            ])
        yield buf.getvalue()

    filename = f"escAMPpred_{task_id[:8]}.csv"
    return Response(
        stream_with_context(generate()),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )
