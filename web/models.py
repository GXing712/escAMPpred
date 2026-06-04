"""
web/models.py
数据库 ORM 模型定义
  - User : 用户表（注册 / 登录）
  - Task : 预测任务表（提交 → 异步执行 → 查询结果）
"""

import json
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


# ══════════════════════════════════════════════════
# User 表
# ══════════════════════════════════════════════════

class User(UserMixin, db.Model):
    """
    用户表
    UserMixin 提供 Flask-Login 所需的 is_authenticated / get_id 等方法
    """
    __tablename__ = "users"

    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(64),  unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

    # 一个用户拥有多个任务
    tasks = db.relationship("Task", backref="owner", lazy="dynamic",
                            cascade="all, delete-orphan")

    def set_password(self, raw_password: str):
        """存储哈希密码，绝不明文保存"""
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    def __repr__(self):
        return f"<User {self.username}>"


# ══════════════════════════════════════════════════
# Task 表
# ══════════════════════════════════════════════════

class TaskStatus:
    """任务状态常量"""
    PENDING = "pending"    # 已提交，等待执行
    RUNNING = "running"    # 正在执行
    DONE    = "done"       # 执行完成
    FAILED  = "failed"     # 执行失败


class Task(db.Model):
    """预测任务表"""
    __tablename__ = "tasks"

    id          = db.Column(db.Integer, primary_key=True)
    user_id     = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    task_id     = db.Column(db.String(64), unique=True, nullable=False, index=True)
                  # UUID 字符串，前端用此 ID 轮询状态
    input_text  = db.Column(db.Text, nullable=False)
                  # 原始输入（FASTA 文本或单条序列）
    seq_count   = db.Column(db.Integer, default=1)
                  # 本次提交的序列数量
    status      = db.Column(db.String(16), default=TaskStatus.PENDING, index=True)
    result_json = db.Column(db.Text, nullable=True)
                  # 预测结果列表，以 JSON 字符串存储
    error_msg   = db.Column(db.Text, nullable=True)
                  # 失败时的错误信息
    created_at  = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    finished_at = db.Column(db.DateTime, nullable=True)

    # ── result 存取快捷方法 ────────────────────────
    def set_result(self, result: list):
        """把预测结果列表序列化后存入数据库，同时更新状态"""
        self.result_json = json.dumps(result, ensure_ascii=False)
        self.status      = TaskStatus.DONE
        self.finished_at = datetime.utcnow()

    def get_result(self) -> list:
        """从数据库反序列化预测结果"""
        if self.result_json:
            return json.loads(self.result_json)
        return []

    def to_dict(self) -> dict:
        """序列化为字典，供 JSON 接口返回给前端"""
        return {
            "task_id":    self.task_id,
            "status":     self.status,
            "seq_count":  self.seq_count,
            "result":     self.get_result() if self.status == TaskStatus.DONE else [],
            "error":      self.error_msg,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s":  (
                round((self.finished_at - self.created_at).total_seconds(), 1)
                if self.finished_at else None
            ),
        }

    def __repr__(self):
        return f"<Task {self.task_id[:8]}… [{self.status}]>"
