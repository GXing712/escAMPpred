"""
init_db.py
一键初始化数据库：
  1. 连接 MySQL，自动创建 escamppred 数据库（如不存在）
  2. 在 Flask 上下文中创建所有数据表
  3. 可选：创建一个测试账号

用法：
  python init_db.py
  python init_db.py --create-user admin 123456
"""

import sys
import argparse
import pymysql
from app import create_app
from web.models import db, User
import config


def create_database():
    """如果数据库不存在则自动创建"""
    conn = pymysql.connect(
        host=config.DB_HOST,
        port=config.DB_PORT,
        user=config.DB_USER,
        password=config.DB_PASSWORD,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{config.DB_NAME}` "
                f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        conn.commit()
        print(f"[DB] 数据库 `{config.DB_NAME}` 已就绪")
    finally:
        conn.close()


def create_tables(app):
    """在 Flask 上下文中创建所有数据表"""
    with app.app_context():
        db.create_all()
        print("[DB] 数据表创建完成：users, tasks")


def create_test_user(app, username: str, password: str):
    """创建测试账号（账号已存在则跳过）"""
    with app.app_context():
        if User.query.filter_by(username=username).first():
            print(f"[DB] 用户 `{username}` 已存在，跳过")
            return
        user = User(username=username)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        print(f"[DB] 测试账号已创建：{username} / {password}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="escAMPpred 数据库初始化")
    parser.add_argument(
        "--create-user", nargs=2, metavar=("USERNAME", "PASSWORD"),
        help="同时创建一个测试用户，例如：--create-user admin 123456"
    )
    args = parser.parse_args()

    print("=" * 45)
    print("escAMPpred 数据库初始化")
    print("=" * 45)

    # 步骤 1：建库
    try:
        create_database()
    except Exception as e:
        print(f"[错误] 无法连接 MySQL：{e}")
        print("请检查 config.py 中的数据库配置（DB_USER / DB_PASSWORD / DB_HOST）")
        sys.exit(1)

    # 步骤 2：建表
    app = create_app()
    create_tables(app)

    # 步骤 3：可选创建测试账号
    if args.create_user:
        username, password = args.create_user
        create_test_user(app, username, password)

    print("\n初始化完成！启动项目：")
    print("  1. redis-server")
    print("  2. celery -A tasks.celery_app worker --loglevel=info --pool=solo")
    print("  3. python app.py")
    print("  4. 访问 http://127.0.0.1:5000")
