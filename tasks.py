"""
tasks.py
Celery 异步任务
Worker 进程在后台执行耗时的预测，不阻塞 Flask 主进程
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # ← 加这行

from celery import Celery
from datetime import datetime
import config

# ── Celery 实例 ────────────────────────────────────────────
celery_app = Celery(
    "escAMPpred",
    broker=config.CELERY_BROKER_URL,
    backend=config.CELERY_RESULT_BACKEND,
)
celery_app.conf.update(
    task_serializer   = "json",
    result_serializer = "json",
    accept_content    = ["json"],
    timezone          = "Asia/Shanghai",
    enable_utc        = True,
    result_expires    = 86400,     # 任务结果保留 24 小时后自动清理
)

# ── Worker 进程级别的 Flask app 缓存 ───────────────────────
# 每个 Worker 进程只创建一次 Flask app，避免重复初始化
_flask_app = None

def _get_flask_app():
    global _flask_app
    if _flask_app is None:
        from app import create_app
        _flask_app = create_app()
    return _flask_app


# ══════════════════════════════════════════════════
# 预测任务
# ══════════════════════════════════════════════════

@celery_app.task(bind=True, name="tasks.run_prediction")
def run_prediction(self, task_id: str, sequences: list):
    """
    异步执行 AMP 预测
    Args:
        task_id:   数据库中的 Task.task_id
        sequences: 已解析好的氨基酸序列列表
    """
    # 导入放在函数内，避免 Worker 启动时就加载大模型
    from web.models import db, Task, TaskStatus
    from model.predict import AMPPredictor

    flask_app = _get_flask_app()

    with flask_app.app_context():
        task = Task.query.filter_by(task_id=task_id).first()
        if not task:
            return {"error": "task not found"}

        # 标记为"执行中"
        task.status = TaskStatus.RUNNING
        db.session.commit()

        try:
            predictor = AMPPredictor.get_instance()
            results   = predictor.predict_batch(sequences)

            task.set_result(results)    # 内部设置 status=DONE + finished_at
            db.session.commit()

            return {"ok": True, "count": len(results)}

        except Exception as exc:
            task.status     = TaskStatus.FAILED
            task.error_msg  = str(exc)
            task.finished_at = datetime.utcnow()
            db.session.commit()
            raise exc    # 让 Celery Worker 记录完整 traceback
