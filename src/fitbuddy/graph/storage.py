import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from fitbuddy.utils.config import config as app_config

DB_PATH = app_config["storage"]["db_path"]

conn = sqlite3.connect(DB_PATH, check_same_thread=False)

checkpointer = SqliteSaver(conn=conn)


def config_for(user_id: str):
    thread_id = f"user-{user_id}"
    return {"configurable": {"thread_id": thread_id}}


if __name__ == "__main__":
    import os

    config = config_for("asha")
    print("config:", config)
    print(
        "ok  " if config == {"configurable": {"thread_id": "user-asha"}} else "FAIL", "config shape"
    )
    print("ok  " if config_for("asha") == config_for("asha") else "FAIL", "same user, same thread")
    print(
        "ok  " if config_for("asha") != config_for("mira") else "FAIL",
        "different users, different threads",
    )
    print("ok  " if os.path.exists("fitbuddy.db") else "FAIL", "fitbuddy.db exists")
    print(
        f"saved checkpoints for user-asha: {len(list(checkpointer.list(config)))}  (0 before any chat)"
    )
