#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ZCode 对话记录查看器 —— 后端服务。

以只读方式打开 ZCode 自己的本地数据库，在内存里建一份索引，通过仅限本机
（127.0.0.1）的 HTTP 接口供网页前端查询。不修改 ZCode 的任何文件，不联网。

用到的两个库（都在 ZCode 数据目录下，默认 ~/.zcode）：
  cli/db/db.sqlite        session / message / part 三张表，对话正文在 part.data（JSON）
  v2/tasks-index.sqlite   tasks / projects / project_roots，提供项目名、归档、模型等

启动：python server.py [--port 8765] [--no-browser] [--zcode-dir 路径]
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

APP = "zcode-chat-viewer"
HERE = Path(__file__).resolve().parent
DB_REL = os.path.join("cli", "db", "db.sqlite")
TASKS_REL = os.path.join("v2", "tasks-index.sqlite")

# 对话详情里各类内容的默认截断长度。列表里只放短预览，展开时再按 part 取全文，
# 这样上千次工具调用的长会话也不会一次灌给浏览器好几兆
LIMITS = {"text": 200_000, "think": 400, "tool_out": 300, "tool_in": 300, "hidden": 240}
SEARCH_RESULT_CAP = 500      # 一次搜索最多返回多少个会话
HITS_PER_SESSION = 200       # 每个会话最多回报多少处命中，供前端逐处跳转
FRESH_INTERVAL = 2           # 每隔几秒看一眼数据库文件有没有变
REBUILD_INTERVAL = 15        # 数据库持续有写入时，最少隔多少秒重建一次索引


# ---------------------------------------------------------------- 小工具

def norm_path(p):
    """统一成可比对的形式：小写、正斜杠规范掉（仅 Windows 下大小写不敏感）。"""
    return os.path.normcase(os.path.normpath(p)) if p else ""


def open_ro(path):
    """只读打开 SQLite。ZCode 运行期间也在写这个库，WAL 模式下读写互不阻塞。"""
    con = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=8)
    con.row_factory = sqlite3.Row
    # 这两个只影响本连接怎么读，不会写库；库有一百多兆，给个大点的缓存扫起来快
    con.execute("pragma cache_size=-65536")
    con.execute("pragma mmap_size=268435456")
    return con


def table_columns(con, table):
    return {r["name"] for r in con.execute(f'pragma table_info("{table}")')}


def select_sql(con, table, wanted):
    """各版本 ZCode 的字段略有出入，缺的列补 null，查询不会因此失败。"""
    cols = table_columns(con, table)
    return ", ".join(c if c in cols else f"null as {c}" for c in wanted) if cols else ""


def split_model(raw):
    """'provider/GLM-5.2$max' -> ('GLM-5.2', 'max')。"""
    if not isinstance(raw, str) or not raw:
        return "", ""
    name = raw.rsplit("/", 1)[-1]
    if "$" in name:
        name, variant = name.split("$", 1)
        return name, variant
    return name, ""


def msg_model(d):
    """从消息 JSON 里取出模型名。不同版本字段名不一样（modelId / modelID / modelSelection），都试一遍。"""
    model = d.get("model")
    name = model.get("modelID") or model.get("modelId") if isinstance(model, dict) else None
    name = name or d.get("modelID") or d.get("modelId")
    sel = d.get("modelSelection")
    if not name and isinstance(sel, dict):
        name = sel.get("modelId") or sel.get("modelID")
    variant = d.get("variant") or d.get("reasoningLevel")
    if not variant and isinstance(sel, dict):
        options = sel.get("options")
        if isinstance(options, dict):
            variant = options.get("reasoningLevel")
    if not name:
        return ""
    return f"{name}${variant}" if variant else name


def as_text(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return str(v)


def err_text(e):
    """把各种形状的 error 字段压成一句人话。"""
    if isinstance(e, dict):
        if isinstance(e.get("message"), str):
            return e["message"]
        data = e.get("data")
        if isinstance(data, dict) and isinstance(data.get("message"), str):
            return data["message"]
        name = e.get("name")
        return (f"{name}: " if name else "") + as_text(data if data is not None else e)
    return as_text(e)


def token_sum(t):
    """一条消息的 token 用量 = input + output + reasoning（已核对：与各步骤之和一致）。
    cache.read 是 input 的子集，不能再加一遍。"""
    if not isinstance(t, dict):
        return 0
    return sum(int(t.get(k) or 0) for k in ("input", "output", "reasoning"))


def shrink(v, limit=LIMITS["tool_in"], depth=0):
    """把工具入参里的长字符串截短、保留结构，够前端生成一行摘要用。"""
    if isinstance(v, str):
        return v if len(v) <= limit else v[:limit] + f"…（共 {len(v)} 字符）"
    if depth >= 8:
        return "…"
    if isinstance(v, dict):
        return {str(k): shrink(x, limit, depth + 1) for k, x in v.items()}
    if isinstance(v, list):
        return [shrink(x, limit, depth + 1) for x in v[:300]]
    return v


def clip(text, limit):
    return text[:limit], int(len(text) > limit)


def classify(d, types, syn_part):
    """判断一条消息属于哪一类，规则照搬 ZCode 界面自己的判断（bundle 里的 GS 函数）。

    返回 (类别, 细分标签)。类别：
      user      用户真实输入         asst      助手的可见回复
      timeline  时间线上的标记       summary   上下文压缩摘要
      hidden    运行时注入的系统消息（默认不显示）
    """
    role = d.get("role")
    sem = d.get("semantics")
    if d.get("summary") is not None or d.get("hasSummary") or (isinstance(sem, dict) and sem.get("kind") == "compact_summary"):
        return "summary", "compact_summary"
    if isinstance(sem, dict):
        kind = sem.get("kind")
        ui = sem.get("uiVisibility")
        transcript = sem.get("transcriptVisibility")
        if kind == "timeline_event" and ui != "hidden":
            return "timeline", kind
        if sem.get("origin") == "real_user" and d.get("synthetic") is not True and d.get("visibility") != "model-only":
            return "user", kind
        if role == "assistant" and kind == "assistant_response" and ui == "visible" and transcript == "visible":
            return "asst", kind
        if sem.get("providerVisibility") == "visible":
            return "hidden", kind
        if kind == "fork_notice":
            return "timeline", kind
        if sem.get("origin") == "agent_runtime" or ui == "hidden" or transcript == "hidden":
            return "hidden", kind
    # 以下是没有 semantics 的旧数据
    if d.get("visibility") == "model-only" or "compaction" in types:
        return "hidden", "legacy"
    if types and types <= {"timeline"}:
        return "timeline", "legacy"
    if d.get("synthetic") is True or syn_part:
        return "hidden", "legacy"
    return ("asst" if role == "assistant" else "user"), "legacy"


HIDDEN_LABELS = {
    "total_tokens_reminder": "Token 用量提醒", "todo_reminder": "待办提醒", "environment": "环境信息",
    "background_notification": "后台任务通知", "date": "日期提醒", "model": "模型切换提醒",
    "skills_listing": "技能列表", "agent_listing_delta": "子代理列表", "context_prefix": "上下文前缀",
    "resume_referenced_session_context": "引用会话上下文", "interrupt_marker": "中断标记",
    "plugin_reference": "插件引用", "runtime_mode": "运行模式", "session_context": "会话上下文",
    "plan_mode_exit": "退出计划模式", "task_status": "任务状态", "silent_turn_reminder": "静默轮次提醒",
    "system_reminder": "系统提醒", "compact_summary": "压缩摘要",
}


def hidden_label(d):
    sem = d.get("semantics")
    if isinstance(sem, dict):
        source = sem.get("source")
        if source in HIDDEN_LABELS:
            return HIDDEN_LABELS[source]
        kind = sem.get("kind")
        if kind in HIDDEN_LABELS:
            return HIDDEN_LABELS[kind]
    return "系统提醒"


def make_snippet(text, terms, width=80):
    """截取第一处命中的上下文。terms 是 casefold 过的关键词，返回的是原文。"""
    folded = text.casefold()
    best = min((i for i in (folded.find(t) for t in terms) if i >= 0), default=-1)
    if best < 0:
        return text[:width * 2].replace("\n", " ")
    # 个别字符 casefold 后长度会变（ß -> ss），位置可能对不上，夹一下保险
    best = min(best, len(text))
    start = max(0, best - width // 2)
    end = min(len(text), best + width)
    return ("…" if start else "") + text[start:end].replace("\n", " ") + ("…" if end < len(text) else "")


def file_part(p):
    """附件显示成一个小标签。ZCode 自己存的附件只有地址没有文件名，就按类型叫它"图片""文件"。"""
    url = p.get("url") or ""
    mime = p.get("mime") or ""
    name = p.get("filename") or ""
    if not name:
        if url.startswith("zcode-artifact://"):
            name = "PDF" if "pdf" in mime else {"image": "图片", "application": "文件", "text": "文本"}.get(mime.split("/")[0], "附件")
        else:
            name = url.replace("\\", "/").rsplit("/", 1)[-1] or "附件"
    return {"ty": "file", "name": name, "mime": mime}


def mark_part(p):
    """时间线上的标记：模型切换、分叉、上下文压缩。"""
    kind = p.get("timelineType") or p.get("type")
    if kind == "model_change":
        frm = p.get("fromModelSelection") or p.get("fromModel") or {}
        to = p.get("toModelSelection") or p.get("toModel") or {}
        def label(m):
            name = m.get("modelId") or m.get("modelID") or ""
            options = m.get("options")
            variant = options.get("reasoningLevel") if isinstance(options, dict) else m.get("variant")
            return f"{name} {variant}".strip() if variant else name
        return {"ty": "mark", "x": f"切换模型：{label(frm)} → {label(to)}"}
    if kind == "session_fork":
        return {"ty": "mark", "x": "从这里分叉出新会话（Fork）"}
    if kind == "context_compaction" or kind == "compaction":
        reason = {"context_limit": "上下文接近上限", "manual": "手动"}.get(p.get("compactReason"), p.get("compactReason") or "")
        return {"ty": "mark", "x": "压缩上下文" + (f"（{reason}）" if reason else "")}
    return {"ty": "mark", "x": kind or ""}


def visible_part(pid, p):
    """助手消息里需要显示的 part。"""
    kind = p.get("type")
    if kind == "text":
        if p.get("synthetic"):
            return None
        text = p.get("text") or ""
        if not text.strip():
            return None
        x, tr = clip(text, LIMITS["text"])
        return {"ty": "text", "x": x, "tr": tr}
    if kind == "reasoning":
        text = p.get("text") or ""
        t = p.get("time") or {}
        x, tr = clip(text, LIMITS["think"])
        return {"ty": "think", "id": pid, "x": x, "tr": tr, "n": len(text), "t0": t.get("start"), "t1": t.get("end")}
    if kind == "tool":
        state = p.get("state") or {}
        out, out_tr = clip(as_text(state.get("output")), LIMITS["tool_out"])
        t = state.get("time") or {}
        return {
            "ty": "tool", "id": pid, "tool": p.get("tool") or "?", "st": state.get("status") or "",
            "in": shrink(state.get("input")), "out": out, "tr": out_tr,
            "err": err_text(state.get("error"))[:2000] if state.get("error") else "",
            "t0": t.get("start"), "t1": t.get("end"), "title": state.get("title") or "",
        }
    if kind == "file":
        return file_part(p)
    if kind in ("timeline", "compaction"):
        return mark_part(p)
    return None     # step-start / step-finish 只是步骤分隔，没有内容


def msg_info(d):
    info = {}
    name, variant = split_model(msg_model(d))
    if name:
        info["model"] = name
        if variant:
            info["variant"] = variant
    if d.get("mode"):
        info["mode"] = d["mode"]
    tok = token_sum(d.get("tokens"))
    if tok:
        info["tok"] = tok
    tm = d.get("time") if isinstance(d.get("time"), dict) else {}
    if tm.get("created") and tm.get("completed"):
        info["dur"] = tm["completed"] - tm["created"]
    if d.get("error"):
        info["err"] = err_text(d["error"])[:1000]
    if d.get("finish") and d.get("finish") != "stop":
        info["finish"] = d["finish"]
    return info


def public_session(s):
    return {k: v for k, v in s.items() if not k.startswith("_")}


# ---------------------------------------------------------------- 索引：一次全量扫描得到的快照

class Index:
    """启动时把两个库扫一遍建好的只读快照，建好之后不再变化；要更新就整个重建。"""

    def __init__(self, zdir):
        self.zdir = zdir
        self.db = zdir / DB_REL
        self.tasks_db = zdir / TASKS_REL
        if not self.db.exists():
            raise FileNotFoundError(f"找不到 ZCode 的对话数据库：{self.db}")
        self.v = int(time.time() * 1000)
        self.built_at = time.time()
        self.build_ms = 0
        self.sessions = {}
        self.projects = {}
        self.counts = {}
        self.range = {"min": 0, "max": 0}
        self._tasks = {}
        self._projects = {}
        self._roots = []
        self._unfiled = {}
        self._msgs = {}
        t0 = time.perf_counter()
        self._load_tasks()
        self._load_sessions()
        self._load_messages()
        self._load_parts()
        self._finish()
        self.build_ms = int((time.perf_counter() - t0) * 1000)

    # ---- 建索引的四步

    def _load_tasks(self):
        """任务索引库只是补充信息（项目名、归档、模型），读不到也不影响主数据。"""
        if not self.tasks_db.exists():
            return
        con = open_ro(self.tasks_db)
        try:
            sql = select_sql(con, "projects", ["project_id", "name", "pinned", "deleted"])
            for r in con.execute(f"select {sql} from projects"):
                self._projects[r["project_id"]] = {"id": r["project_id"], "name": r["name"] or "", "roots": []}
            sql = select_sql(con, "project_roots", ["project_id", "root_path", "position"])
            for r in con.execute(f"select {sql} from project_roots order by position"):
                project = self._projects.get(r["project_id"])
                if project is not None and r["root_path"]:
                    project["roots"].append(r["root_path"])
                    self._roots.append((norm_path(r["root_path"]), r["project_id"]))
            wanted = ["task_id", "title", "task_status", "mode", "model", "created_at", "updated_at", "pinned",
                      "archived", "deleted", "project_id", "meta_json", "cron_automation_id", "migration_source"]
            sql = select_sql(con, "tasks", wanted)
            if not sql:
                return
            for r in con.execute(f"select {sql} from tasks"):
                if r["deleted"]:
                    continue
                try:
                    extra = json.loads(r["meta_json"] or "{}")
                except ValueError:
                    extra = {}
                model = r["model"] or ""
                if model and "$" not in model and isinstance(extra, dict) and extra.get("thoughtLevel"):
                    model += "$" + str(extra["thoughtLevel"])
                self._tasks[r["task_id"]] = {
                    "title": r["title"] or "", "status": r["task_status"] or "", "mode": r["mode"] or "",
                    "model": model, "created": r["created_at"] or 0, "updated": r["updated_at"] or 0,
                    "pinned": bool(r["pinned"]), "archived": bool(r["archived"]),
                    "projectId": r["project_id"] or "", "cron": bool(r["cron_automation_id"]),
                    "imported": bool(r["migration_source"]),
                }
        except sqlite3.Error:
            self._tasks, self._projects, self._roots = {}, {}, []
        finally:
            con.close()

    def _load_sessions(self):
        con = open_ro(self.db)
        try:
            wanted = ["id", "parent_id", "directory", "title", "title_source", "time_created", "time_updated",
                      "time_archived", "time_deleted", "task_type", "version", "last_outcome"]
            sql = select_sql(con, "session", wanted)
            if not sql:
                raise RuntimeError("对话数据库里没有 session 表，ZCode 的存储格式可能变了")
            for r in con.execute(f"select {sql} from session"):
                sid = r["id"]
                if not sid or r["time_deleted"]:      # 正在删除的会话不收
                    continue
                task = self._tasks.get(sid)
                kind = {"subagent_child": "subagent", "fork": "fork", "selection_side_chat": "side"}.get(
                    r["task_type"] or "", "interactive")
                title = (r["title"] or (task["title"] if task else "")).strip()
                self.sessions[sid] = {
                    "id": sid, "title": title, "titleSrc": r["title_source"] or "", "dir": r["directory"] or "",
                    "project": "", "created": r["time_created"] or (task and task["created"]) or 0,
                    "updated": max(r["time_updated"] or 0, (task and task["updated"]) or 0),
                    "archived": int(bool(task and task["archived"])), "pinned": int(bool(task and task["pinned"])),
                    "status": (task and task["status"]) or r["last_outcome"] or "",
                    "model": "", "variant": "", "mode": (task and task["mode"]) or "", "type": kind,
                    "parent": r["parent_id"] or "", "cron": int(bool(task and task["cron"])),
                    "imported": int(bool(task and task["imported"])), "version": r["version"] or "",
                    "nPrompt": 0, "nMsg": 0, "nTool": 0, "nErr": 0, "tok": 0, "first": "", "prompts": [],
                    "_p": [],       # [(消息 id, 序号, 时间, 提问原文, casefold 后的文本)]
                    "_a": [],       # [(消息 id, 回复原文, casefold 后的文本)]
                    "_pa": "",      # 标题 + 全部提问 + 全部回复，casefold 后的整体，用于快速筛选
                    "_model": "",   # 最近一次回复用的模型，任务索引里没有模型时兜底
                }
        finally:
            con.close()

    def _load_messages(self):
        con = open_ro(self.db)
        try:
            keep_keys = ("role", "semantics", "synthetic", "visibility", "mode", "finish", "tokens")
            for mid, sid, seq, created, data in con.execute(
                    "select id, session_id, sequence, time_created, data from message"):
                if sid not in self.sessions:
                    continue
                try:
                    d = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                tm = d.get("time") if isinstance(d.get("time"), dict) else {}
                m = {k: d[k] for k in keep_keys if k in d}
                if "summary" in d:
                    m["hasSummary"] = True
                model = msg_model(d)
                if model:
                    m["model"] = model
                self._msgs[mid] = {
                    "id": mid, "sid": sid, "seq": seq if seq is not None else created,
                    "t": tm.get("created") or created or 0, "d": m, "syn": False, "types": set(), "texts": [],
                }
        finally:
            con.close()

    def _load_parts(self):
        con = open_ro(self.db)
        try:
            for mid, sid, data in con.execute("select message_id, session_id, data from part"):
                m = self._msgs.get(mid)
                if m is None:
                    continue
                if data.startswith('{"type":"step-'):      # step-start / step-finish 是空壳，省掉三分之一的解析
                    continue
                try:
                    p = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(p, dict):
                    continue
                kind = p.get("type")
                if p.get("synthetic"):
                    m["syn"] = True
                if kind == "text":
                    m["types"].add("text")
                    m["texts"].append((p.get("text") or "", bool(p.get("synthetic"))))
                    continue
                if kind:
                    m["types"].add(kind)
                if kind == "tool":
                    s = self.sessions.get(sid)
                    if s is not None:
                        s["nTool"] += 1
                        if (p.get("state") or {}).get("status") == "error":
                            s["nErr"] += 1
        finally:
            con.close()

    def _finish(self):
        for m in self._msgs.values():
            s = self.sessions.get(m["sid"])
            if s is None:
                continue
            d = m["d"]
            cat, _ = classify(d, m["types"], m["syn"])
            if cat == "user":
                text = "\n".join(t for t, synthetic in m["texts"] if not synthetic).strip()
                if text:
                    s["_p"].append((m["id"], m["seq"], m["t"], text))
                    s["nPrompt"] += 1
            elif cat == "asst":
                s["nMsg"] += 1
                text = "\n".join(t for t, synthetic in m["texts"] if not synthetic).strip()
                if text:
                    s["_a"].append((m["id"], text))
                if d.get("model"):
                    s["_model"] = d["model"]
                s["tok"] += token_sum(d.get("tokens"))
        self._msgs = None

        workspace = norm_path(str(self.zdir / "workspace"))
        for s in self.sessions.values():
            s["_p"].sort(key=lambda e: (e[1], e[2]))
            s["_p"] = [(mid, t, text, text.casefold()) for mid, _, t, text in s["_p"]]
            s["_a"] = [(mid, text, text.casefold()) for mid, text in s["_a"]]
            s["prompts"] = [{"m": mid, "t": t, "x": text} for mid, t, text, _ in s["_p"]]
            s["first"] = s["_p"][0][2][:200] if s["_p"] else ""
            if not s["title"]:
                s["title"] = s["first"][:80] or "(无标题)"
            s["model"], s["variant"] = split_model((self._tasks.get(s["id"]) or {}).get("model") or s["_model"])
            s["_pa"] = "\n".join([s["title"]] + [e[2] for e in s["_p"]] + [e[1] for e in s["_a"]]).casefold()

            # 归入项目：任务索引里的 project_id 优先，其次按目录找最长的匹配根目录，都不中就按目录现造一个
            task = self._tasks.get(s["id"])
            project = task["projectId"] if task else None
            if project not in self._projects:
                project = self._project_by_dir(s["dir"], workspace)
            s["project"] = project
        for s in self.sessions.values():
            if s["type"] == "subagent" and s["parent"] in self.sessions:
                s["project"] = self.sessions[s["parent"]]["project"]     # 子会话跟着父会话走

        for sid, s in self.sessions.items():
            del s["_model"]
            project = self.projects.setdefault(s["project"], self._project_meta(s["project"]))
            project["count"] += 1
        order = sorted(self.sessions, key=lambda k: (-self.sessions[k]["updated"], k))
        self.sessions = {k: self.sessions[k] for k in order}
        times = [s["created"] for s in self.sessions.values() if s["created"]]
        self.range = {"min": min(times) if times else 0, "max": max(times) if times else 0}
        self.counts = {
            "sessions": len(self.sessions),
            "visible": sum(1 for s in self.sessions.values() if s["type"] != "subagent"),
            "prompts": sum(s["nPrompt"] for s in self.sessions.values()),
            "messages": sum(s["nMsg"] for s in self.sessions.values()),
        }

    def _project_by_dir(self, directory, workspace):
        d = norm_path(directory)
        best, best_len = None, -1
        for root, pid in self._roots:
            if (d == root or d.startswith(root + os.sep)) and len(root) > best_len:
                best, best_len = pid, len(root)
        if best:
            return best
        if d == workspace or d.startswith(workspace + os.sep):
            return "__drafts__"
        self._unfiled[d] = directory      # 记下原始大小写，显示时用
        return "dir:" + d

    def _project_meta(self, pid):
        if pid in self._projects:
            p = self._projects[pid]
            return {"id": pid, "name": p["name"] or pid, "root": p["roots"][0] if p["roots"] else "", "count": 0}
        if pid == "__drafts__":
            return {"id": pid, "name": "草稿工作区", "root": str(self.zdir / "workspace"), "count": 0}
        root = self._unfiled.get(pid[4:], "")
        return {"id": pid, "name": os.path.basename(root.rstrip("\\/")) or "未归类", "root": root, "count": 0}

    # ---- 查询

    def search(self, q, deep=False):
        """全文搜索。多个关键词之间是"并且"的关系；默认只搜标题、提问和回复，
        deep=True 时再回库扫一遍思考过程和工具输出（文本量大，不常驻内存）。"""
        t0 = time.perf_counter()
        shown = list(dict.fromkeys(q.split()))                  # 原样保留，给前端做高亮
        terms = [t.casefold() for t in shown]
        if not terms:
            return {"q": q, "ms": 0, "terms": [], "results": {}}
        wanted = set(terms)
        deep_hits = self._deep_hits(terms) if deep else {}
        results = {}
        for sid, s in self.sessions.items():
            found = {t for t in terms if t in s["_pa"]}
            extra = deep_hits.get(sid)
            if extra:
                if not wanted <= found | extra["found"]:
                    continue
            elif found != wanted:
                continue
            hits = []
            total = 0
            for mid, _, text, folded in s["_p"]:
                n = sum(folded.count(t) for t in terms)
                if n:
                    total += n
                    hits.append({"m": mid, "f": "prompt", "n": n, "snip": make_snippet(text, terms)})
            for mid, text, folded in s["_a"]:
                n = sum(folded.count(t) for t in terms)
                if n:
                    total += n
                    # 摘要只给前若干条算（前端也只拿这么多），总数照常累加
                    hits.append({"m": mid, "f": "answer", "n": n,
                                 "snip": make_snippet(text, terms) if len(hits) < HITS_PER_SESSION else ""})
            if not hits and not extra:       # 只在标题里命中
                hits.append({"m": "", "f": "title", "n": 1, "snip": make_snippet(s["title"], terms)})
                total = 1
            entry = {"n": total + (extra["n"] if extra else 0), "hits": hits[:HITS_PER_SESSION]}
            if extra:
                entry["deep"] = extra["hits"]
                entry["snip"] = extra["snip"]
            if hits:
                entry["snip"] = hits[0]["snip"]    # 提问里的命中排在最前，摘要优先用提问
            results[sid] = entry
        if len(results) > SEARCH_RESULT_CAP:
            results = dict(sorted(results.items(), key=lambda kv: -kv[1]["n"])[:SEARCH_RESULT_CAP])
        return {"q": q, "ms": int((time.perf_counter() - t0) * 1000), "terms": shown, "results": results}

    def _deep_hits(self, terms):
        """在思考过程和工具输出里找关键词。先用 LIKE 粗筛，再解析 JSON 精确核对。"""
        out = {}
        # 库里存的是 JSON 文本，引号和反斜杠都带着转义，粗筛时把它们去掉免得漏掉
        needle = re.sub(r'["\\]', "", terms[0])
        if not needle:
            return out
        like = "%" + needle.replace("%", "\\%").replace("_", "\\_") + "%"
        con = open_ro(self.db)
        try:
            rows = con.execute("select id, message_id, session_id, data from part where data like ? escape '\\'", (like,))
            for pid, mid, sid, data in rows:
                if sid not in self.sessions:
                    continue
                try:
                    p = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(p, dict):
                    continue
                kind = p.get("type")
                if kind == "reasoning":
                    text, field = p.get("text") or "", "think"
                elif kind == "tool":
                    state = p.get("state") or {}
                    text, field = as_text(state.get("input")) + "\n" + as_text(state.get("output")), "tool"
                else:
                    continue
                folded = text.casefold()
                found = [t for t in terms if t in folded]
                if not found:
                    continue
                entry = out.setdefault(sid, {"n": 0, "found": set(), "hits": [], "snip": ""})
                entry["n"] += sum(folded.count(t) for t in found)
                entry["found"].update(found)
                if len(entry["hits"]) < HITS_PER_SESSION:
                    entry["hits"].append({"m": mid, "f": field, "pid": pid, "n": sum(folded.count(t) for t in found)})
                if not entry["snip"]:
                    entry["snip"] = make_snippet(text, terms)
        finally:
            con.close()
        return out


# ---------------------------------------------------------------- 按需从库里读单个会话 / 单个 part 的全文

def load_detail(db, sid, with_hidden=False):
    """读出一个会话的完整对话。系统消息（hidden）和压缩摘要（summary）默认不带，前端打开开关时才要。"""
    con = open_ro(db)
    try:
        if con.execute("select 1 from session where id = ?", (sid,)).fetchone() is None:
            return None
        msgs = con.execute(
            "select id, sequence, time_created, data from message where session_id = ? order by sequence, time_created, id",
            (sid,)).fetchall()
        grouped = {}
        for i in range(0, len(msgs), 400):      # IN 里的参数个数有上限，分批查
            chunk = [m["id"] for m in msgs[i:i + 400]]
            sql = ("select id, message_id, sequence, time_created, data from part where message_id in (%s) "
                   "order by sequence, time_created, id" % ",".join("?" * len(chunk)))
            for p in con.execute(sql, chunk):
                grouped.setdefault(p["message_id"], []).append(p)
    finally:
        con.close()

    out = []
    for m in msgs:
        try:
            d = json.loads(m["data"])
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        parsed = []
        for p in grouped.get(m["id"], []):
            try:
                pd = json.loads(p["data"])
            except ValueError:
                continue
            if isinstance(pd, dict):
                parsed.append((p["id"], pd))
        types = {pd.get("type") for _, pd in parsed}
        synthetic = any(pd.get("synthetic") for _, pd in parsed)
        cat, label = classify(d, types, synthetic)
        if cat in ("hidden", "summary") and not with_hidden:
            continue
        tm = d.get("time") if isinstance(d.get("time"), dict) else {}
        item = {"id": m["id"], "k": cat, "lb": "", "t": tm.get("created") or m["time_created"] or 0,
                "seq": m["sequence"], "m": {}, "p": []}
        if cat == "user":
            for _, pd in parsed:
                if pd.get("type") == "text" and not pd.get("synthetic"):
                    text = pd.get("text") or ""
                    if text.strip():
                        x, tr = clip(text, LIMITS["text"])
                        item["p"].append({"ty": "text", "x": x, "tr": tr})
                elif pd.get("type") == "file":
                    item["p"].append(file_part(pd))
        elif cat == "asst":
            item["m"] = msg_info(d)
            for pid, pd in parsed:
                part = visible_part(pid, pd)
                if part:
                    item["p"].append(part)
        elif cat == "summary":
            summary = d.get("summary")
            text = summary.get("body") if isinstance(summary, dict) else ""
            if not text:
                text = "\n".join(pd.get("text") or "" for _, pd in parsed if pd.get("type") == "text")
            x, tr = clip(text, 50_000)
            item["lb"] = "上下文压缩摘要"
            item["p"].append({"ty": "text", "x": x, "tr": tr})
        elif cat == "timeline":
            item["p"] = [mark_part(pd) for _, pd in parsed if pd.get("type") in ("timeline", "compaction")]
        else:
            text = next((pd.get("text") for _, pd in parsed if pd.get("type") == "text" and pd.get("text")), "")
            item["lb"] = hidden_label(d)
            if text.strip():
                x, tr = clip(text, LIMITS["hidden"])
                item["p"].append({"ty": "text", "x": x, "tr": tr})
        if item["p"] or item["m"].get("err"):
            out.append(item)
    return {"messages": out}


def load_part(db, pid):
    con = open_ro(db)
    try:
        row = con.execute("select data from part where id = ?", (pid,)).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    p = json.loads(row["data"])
    kind = p.get("type")
    if kind == "tool":
        state = p.get("state") or {}
        return {"id": pid, "type": kind, "in": state.get("input"),
                "out": clip(as_text(state.get("output")), 2_000_000)[0], "err": err_text(state.get("error"))}
    return {"id": pid, "type": kind, "text": p.get("text") or ""}


# ---------------------------------------------------------------- 服务

class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def wal_of(path):
    return Path(str(path) + "-wal")


def stamp_of(*paths):
    """这些文件里最新的修改时间；ZCode 写库时改的是 -wal，所以把它也算上。"""
    return max((os.path.getmtime(p) for p in paths for p in (p, wal_of(p)) if p.exists()), default=0)


class App:
    def __init__(self, zdir):
        self.zdir = zdir
        self.db = zdir / DB_REL
        self.tasks_db = zdir / TASKS_REL
        self.index = None
        self.error = ""
        self.rebuilding = False
        self._lock = threading.Lock()
        self._checked = 0.0
        self._built = 0.0
        self._stamp = None

    def build(self):
        """全量重建索引；同一时刻只跑一个。"""
        with self._lock:
            if self.rebuilding:
                return False
            self.rebuilding = True
            self._built = time.time()
            started = stamp_of(self.db, self.tasks_db)
        try:
            index = Index(self.zdir)
            self.index = index
            self.error = ""
            # 记的是开建那一刻的时间戳：建的过程中库要是又变了，下一轮检查会发现并再建一次
            self._stamp = started
            return True
        except Exception as e:      # 建索引失败不打断服务，把原因报给页面，之后自动重试
            self.error = f"{type(e).__name__}: {e}"
            return False
        finally:
            with self._lock:
                self.rebuilding = False

    def ensure_fresh(self):
        """ZCode 一直在写库，数据库文件变了就在后台重建索引。"""
        now = time.time()
        if now - self._checked < FRESH_INTERVAL:
            return
        self._checked = now
        if self.rebuilding or now - self._built < REBUILD_INTERVAL:
            return
        if self.index is None or stamp_of(self.db, self.tasks_db) != self._stamp:
            threading.Thread(target=self.build, daemon=True).start()

    def meta(self):
        idx = self.index
        info = {"app": APP, "v": idx.v if idx else 0, "buildMs": idx.build_ms if idx else 0,
                "builtAt": int(idx.built_at * 1000) if idx else 0, "rebuilding": self.rebuilding,
                "error": self.error, "zcodeDir": str(self.zdir), "db": str(self.db), "dbOk": self.db.exists()}
        if idx:
            info["counts"] = idx.counts
            info["range"] = idx.range
            info["projects"] = sorted(idx.projects.values(), key=lambda p: (-p["count"], p["name"]))
        return info

    def sessions(self):
        idx = self._ready()
        return {"v": idx.v, "sessions": [public_session(s) for s in idx.sessions.values()]}

    def search(self, q, deep):
        idx = self._ready()
        result = idx.search(q, deep)
        result["v"] = idx.v
        return result

    def detail(self, sid, with_hidden=False):
        idx = self._ready()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", sid):
            raise HttpError(400, "会话 ID 不合法")
        data = load_detail(idx.db, sid, with_hidden)
        if data is None:
            raise HttpError(404, "没有这个会话")
        data["v"] = idx.v
        data["s"] = public_session(idx.sessions[sid]) if sid in idx.sessions else {"id": sid, "title": sid}
        return data

    def part(self, pid):
        idx = self._ready()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", pid):
            raise HttpError(400, "part ID 不合法")
        data = load_part(idx.db, pid)
        if data is None:
            raise HttpError(404, "没有这段内容")
        return data

    def _ready(self):
        if self.index is None:
            raise HttpError(503, self.error or "索引还没建好，请稍后再试")
        return self.index


class Handler(BaseHTTPRequestHandler):
    server_version = "ZCodeChatViewer/1.0"
    protocol_version = "HTTP/1.1"
    app = None

    def log_message(self, fmt, *args):      # 不往控制台刷访问日志
        pass

    def handle_one_request(self):
        # 浏览器关掉页面时连接会被重置，这是常事，不必打印一堆堆栈
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def do_GET(self):
        try:
            self._guard()
            self.app.ensure_fresh()
            url = urlparse(self.path)
            query = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
            self._route(url.path, query)
        except HttpError as e:
            self._reply({"error": str(e)}, e.status)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                                   # 浏览器中途关掉页面，不用管
        except Exception as e:
            self._reply({"error": f"{type(e).__name__}: {e}"}, 500)

    def _guard(self):
        # 对话里什么都有，只认本机地址，别的网站即使解析到 127.0.0.1 也读不到接口
        host = (self.headers.get("Host") or "").split(":")[0].strip().lower()
        if host not in ("127.0.0.1", "localhost"):
            raise HttpError(403, "只允许通过本机地址访问")

    def _route(self, path, query):
        app = self.app
        if path in ("/", "/index.html"):
            return self._file(HERE / "index.html")
        if path == "/api/meta":
            return self._reply(app.meta())
        if path == "/api/sessions":
            return self._reply(app.sessions())
        if path == "/api/search":
            return self._reply(app.search(query.get("q", ""), query.get("deep") in ("1", "true")))
        if path.startswith("/api/session/"):
            return self._reply(app.detail(path[len("/api/session/"):], query.get("hidden") in ("1", "true")))
        if path.startswith("/api/part/"):
            return self._reply(app.part(path[len("/api/part/"):]))
        if path == "/api/refresh":
            threading.Thread(target=app.build, daemon=True).start()
            return self._reply({"ok": True})
        raise HttpError(404, "没有这个地址")

    def _file(self, path):
        try:
            body = path.read_bytes()
        except OSError:
            raise HttpError(404, f"找不到页面文件：{path}")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _reply(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # Windows 上设了 SO_REUSEADDR 会让两个进程绑到同一个端口，所以只在类 Unix 系统上复用地址
    allow_reuse_address = os.name != "nt"


def probe(url):
    """看看这个端口上跑的是不是本程序的另一个实例。"""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # 不走系统代理
        with opener.open(url + "/api/meta", timeout=1.5) as r:
            return json.loads(r.read().decode("utf-8")).get("app") == APP
    except Exception:
        return False


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):      # Windows 控制台默认不是 UTF-8，不设的话中文会乱码
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="ZCode 对话记录查看器")
    ap.add_argument("--port", type=int, default=8765, help="起始端口，被占用时自动往后找")
    ap.add_argument("--zcode-dir", default=os.path.join(os.path.expanduser("~"), ".zcode"), help="ZCode 数据目录")
    ap.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = ap.parse_args()

    zdir = Path(args.zcode_dir).resolve()
    app = App(zdir)
    Handler.app = app
    print("ZCode 对话记录查看器")
    print(f"数据目录：{zdir}")
    # 已经有一个查看器在跑就直接用它，不用再建一遍索引（重复双击时秒开）
    running = f"http://127.0.0.1:{args.port}"
    if probe(running):
        print(f"已经有一个查看器在运行，直接打开：{running}")
        if not args.no_browser:
            webbrowser.open(running)
        return
    if app.build():
        c = app.index.counts
        print(f"已索引 {c['visible']} 个会话（另有 {c['sessions'] - c['visible']} 个子代理会话）、"
              f"{c['prompts']} 条提问，用时 {app.index.build_ms / 1000:.1f} 秒")
    else:
        print(f"建索引失败：{app.error}")
        print("页面照样会打开；修好原因后会自动重试。")

    port = args.port
    httpd = None
    for _ in range(30):
        try:
            httpd = Server(("127.0.0.1", port), Handler)
            break
        except OSError:
            url = f"http://127.0.0.1:{port}"
            if probe(url):
                print(f"已经有一个查看器在运行，直接打开：{url}")
                if not args.no_browser:
                    webbrowser.open(url)
                return
            port += 1
    if httpd is None:
        print(f"从 {args.port} 开始的 30 个端口都被占用了，用 --port 换一个吧")
        sys.exit(1)

    url = f"http://127.0.0.1:{port}"
    print(f"地址：{url}")
    print("关闭此窗口（或按 Ctrl+C）即停止。")
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
