"""校园百事通 —— AI 校园通知助手

运行方式：
    1) pip install -r requirements.txt
    2) streamlit run app.py

模型配置：
    可在页面左侧侧边栏填写 API Key / Base URL / 模型名；
    也可写入 .streamlit/secrets.toml（OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL）。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import uuid
from pathlib import Path

import streamlit as st
from openai import OpenAI

try:
    import pymupdf as fitz  # PyMuPDF 新名称：把 PDF 每页渲染成图片
except ImportError:  # 兼容老版本 PyMuPDF
    try:
        import fitz
    except ImportError:  # 未安装时仅不支持 PDF，不影响图片识别
        fitz = None

try:
    from PIL import Image  # 用于压缩过大的手机截图，降低 token 消耗
except ImportError:
    Image = None


# --------------------------------------------------------------------------- #
# 基础配置
# --------------------------------------------------------------------------- #
MAX_PAGES = 6        # PDF 最多处理页数
MAX_SIDE = 1600      # 图片最长边（像素），超过则等比压缩

st.set_page_config(page_title="校园百事通 · AI 校园通知助手", page_icon="📚", layout="wide")


def secret(key: str, default: str = "") -> str:
    """安全读取 st.secrets：没有 secrets.toml 时不报错。"""
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


EXTRACT_PROMPT = """你是一名校园通知信息提取助手。请仔细阅读用户上传的通知图片，并【只以严格的 JSON 格式】返回提取结果。

【输出规则】
1. 只输出一个 JSON 对象本身：禁止 Markdown 代码块、禁止 ```json 标记、禁止任何解释性文字。
2. JSON 必须包含以下 6 个字段，字段名和类型不可更改、不可遗漏：
   - "event_name": 字符串，活动/通知名称
   - "date": 字符串，活动时间（日期 + 时段）
   - "location": 字符串，活动地点
   - "deadline": 字符串，报名截止日期
   - "summary": 字符串，主要内容，150 字以内
   - "error": 字符串，识别成功时为空字符串 ""
3. 通知中未写明但可正常阅读的字段填 "未提及"，不要编造。
4. 如果图片模糊、倾斜、反光、被截断，或根本不是校园通知，导致无法提取信息：
   - 5 个信息字段全部填 "未识别"；
   - "error" 写一句友好的中文提示，告诉用户原因并建议重新上传，例如："图片比较模糊，关键信息看不清，建议重新拍摄或上传一张更清晰的截图～"

【成功示例】
{"event_name": "AI 前沿讲座", "date": "2026-12-03 19:00", "location": "图书馆报告厅", "deadline": "2026-12-01", "summary": "邀请计算机学院教授分享大模型最新进展。", "error": ""}

【失败示例】
{"event_name": "未识别", "date": "未识别", "location": "未识别", "deadline": "未识别", "summary": "未识别", "error": "图片比较模糊，关键信息看不清，建议重新上传一张更清晰的通知截图～"}"""

QA_SYSTEM_PROMPT = """你是"校园百事通"助手，负责回答学生关于某份校园通知的问题。
用户消息中会给出这份通知的全部已知信息（原文图片 / 提取出的字段）。
回答要求：结合通知内容作答，使用简洁中文；如果通知里确实没有相关信息，直接说明"通知中未提及，建议联系活动主办方确认"，不要编造。"""


# --------------------------------------------------------------------------- #
# 文件 -> 图片
# --------------------------------------------------------------------------- #
def _to_jpeg(data: bytes) -> bytes:
    """压缩图片（长边不超过 MAX_SIDE），降低上传体积与 token 消耗。"""
    if Image is None:
        return data
    try:
        img = Image.open(io.BytesIO(data))
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception:
        return data


def load_images(data: bytes, mime: str) -> tuple[list[bytes], str]:
    """把上传的文件转换为图片字节列表，返回 (图片列表, 提示信息)。"""
    if mime == "application/pdf":
        if fitz is None:
            raise RuntimeError("未安装 PyMuPDF，无法解析 PDF。请执行：pip install PyMuPDF")
        doc = fitz.open(stream=data, filetype="pdf")
        images = []
        for page in list(doc)[:MAX_PAGES]:
            pix = page.get_pixmap(dpi=150)
            images.append(pix.tobytes("png"))
        total = doc.page_count
        doc.close()
        note = f"PDF 共 {total} 页，已处理前 {len(images)} 页。" if total > MAX_PAGES else ""
        return images, note
    return [_to_jpeg(data)], ""


def data_url(image: bytes) -> str:
    mime = "image/png" if image[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(image).decode()}"


# --------------------------------------------------------------------------- #
# AI 调用
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_client(api_key: str, base_url: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url or None)


def parse_json(text: str) -> dict:
    """从模型输出中稳健地取出 JSON 对象。"""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    for candidate in (text, (re.search(r"\{.*\}", text, re.S) or [None])[0]):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return {}


INFO_FIELDS = ("event_name", "date", "location", "deadline", "summary")


def normalize(raw: dict) -> dict:
    """统一字段并判断识别是否失败。

    AI 按约定返回 event_name / date / location / deadline / summary / error 六个字段，
    这里做兜底：字段缺失填 "未提及"，识别失败时给出友好的 error 提示。
    """
    info = {key: str(raw.get(key) or "").strip() or "未提及" for key in INFO_FIELDS}
    info["error"] = str(raw.get("error") or "").strip()

    # 模型没有返回 error、但关键字段几乎全空/未识别时，视为识别失败
    if not info["error"] and sum(info[key] in ("未提及", "未识别") for key in INFO_FIELDS) >= 4:
        info["error"] = "没有从这份文件里认出通知内容，可能是图片太模糊或不是通知截图，建议上传一张更清晰的通知试试～"
    return info


def extract_info(client: OpenAI, model: str, images: list[bytes]) -> dict:
    """调用多模态模型识别通知图片，返回结构化信息。"""
    content = [{"type": "text", "text": EXTRACT_PROMPT}]
    content += [
        {"type": "image_url", "image_url": {"url": data_url(img), "detail": "high"}}
        for img in images
    ]
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=0,
    )
    return normalize(parse_json(resp.choices[0].message.content))


def notice_context(info: dict) -> str:
    """把提取结果拼成通知全文，作为问答的上下文（Context）。"""
    return (
        f"活动名称：{info['event_name']}\n"
        f"活动时间：{info['date']}\n"
        f"活动地点：{info['location']}\n"
        f"报名截止：{info['deadline']}\n"
        f"主要内容：{info['summary']}"
    )


def ask_ai(client: OpenAI, model: str, question: str) -> str:
    """把通知全文作为上下文，连同问题一起发给 AI；首轮同时附带原始通知图片。"""
    messages = st.session_state.api_messages
    if len(messages) == 1:  # 仅 system 消息：首轮提问，补上通知全文与图片
        content = [{
            "type": "text",
            "text": (
                "这是学生正在查看的校园通知，以下是通知全文：\n\n"
                f"{notice_context(st.session_state.extracted)}\n\n"
                "同时附上原始通知图片，如与上述信息有出入，以图片内容为准。"
            ),
        }]
        content += [
            {"type": "image_url", "image_url": {"url": data_url(img)}}
            for img in st.session_state.images
        ]
        content.append({"type": "text", "text": f"我的问题：{question}"})
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": question})

    resp = client.chat.completions.create(model=model, messages=messages, temperature=0.3)
    answer = resp.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": answer})
    return answer


# --------------------------------------------------------------------------- #
# 待办事项
# --------------------------------------------------------------------------- #
def reset_for_new_file(signature: str) -> None:
    st.session_state.file_sig = signature
    st.session_state.extracted = None
    st.session_state.chat = []
    st.session_state.api_messages = [{"role": "system", "content": QA_SYSTEM_PROMPT}]


def add_todo(info: dict) -> bool:
    """把活动的「名称 + 截止日期」存进 st.session_state.todos，返回是否新增成功。"""
    todo = {"id": uuid.uuid4().hex, "name": info["event_name"], "deadline": info["deadline"]}
    for item in st.session_state.todos:
        if item.get("name") == todo["name"] and item.get("deadline") == todo["deadline"]:
            return False
    st.session_state.todos.append(todo)
    return True


# --------------------------------------------------------------------------- #
# 演示模式（Mock）：无网络、无图片时用于演示与截图
# --------------------------------------------------------------------------- #
DEMO_SIG = "demo-mode"
DEMO_DATA_FILE = Path(__file__).with_name("demo_data.json")

# 兜底示例：未运行 mock_data.py 时也能演示
DEMO_INFO = {
    "event_name": "AI 前沿技术讲座",
    "date": "2026-12-03 19:00-20:30",
    "location": "图书馆一楼报告厅",
    "deadline": "2026-12-01 23:59",
    "summary": "邀请计算机学院李教授分享大模型与智能体的最新进展，介绍如何用 AI 提升学习效率。现场设有提问环节，参与者可获得第二课堂学分。",
    "error": "",
}


def mock_extract() -> dict:
    """模拟 OCR + 结构化提取：返回与真实流程字段完全一致的假数据。"""
    return dict(DEMO_INFO)


def demo_activities() -> list[dict]:
    """读取 mock_data.py 生成的 demo_data.json（5 条示例通知）；没有文件时退回内置示例。"""
    try:
        data = json.loads(DEMO_DATA_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return [normalize(item) for item in data]
    except (OSError, json.JSONDecodeError):
        pass
    return [mock_extract()]


def mock_answer(question: str, info: dict) -> str:
    """模拟 AI 问答：按关键词从当前示例通知里取答案，离线也能演示完整链路。"""
    text = question or ""
    if any(word in text for word in ("截止", "报名", "时间", "几点")):
        reply = f"活动时间是 {info['date']}，报名截止 {info['deadline']}。"
    elif any(word in text for word in ("地点", "在哪", "哪里")):
        reply = f"活动地点在 {info['location']}。"
    elif any(word in text for word in ("材料", "带", "准备")):
        reply = f"按通知要求准备即可，通知中提到：{info['summary']}"
    else:
        reply = (
            f"《{info['event_name']}》将于 {info['date']} 在 {info['location']} 举行，"
            f"报名截止 {info['deadline']}。{info['summary']}"
        )
    return f"（演示模式 · 模拟回答）\n\n{reply}"


# --------------------------------------------------------------------------- #
# 页面
# --------------------------------------------------------------------------- #
for key, value in (
    ("todos", []),
    ("chat", []),
    ("extracted", None),
    ("images", []),
    ("file_sig", None),
    ("api_messages", [{"role": "system", "content": QA_SYSTEM_PROMPT}]),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    demo_mode = st.toggle(
        "🎬 演示模式",
        # ?demo=1 打开时直接进入演示模式，评委点开链接即可看到完整数据
        value=st.session_state.file_sig == DEMO_SIG or st.query_params.get("demo") == "1",
        help="无需网络和图片：直接展示示例通知，识别和问答都由本地模拟完成。",
    )

    activities = demo_activities()
    demo_selected = None
    if demo_mode:
        names = [a["event_name"] for a in activities]
        picked = st.selectbox("📚 示例通知", names, key="demo_picker")
        demo_selected = activities[names.index(picked)]

    with st.expander("⚙️ 模型配置", expanded=not demo_mode):
        api_key = st.text_input(
            "API Key",
            value=secret("OPENAI_API_KEY"),
            type="password",
            placeholder="sk-...",
            help="支持 OpenAI 及任何兼容接口（DeepSeek、Kimi、通义、中转站等）",
        )
        base_url = st.text_input("Base URL", value=secret("OPENAI_BASE_URL", "https://api.openai.com/v1"))
        model = st.text_input(
            "模型名称",
            value=secret("OPENAI_MODEL", "gpt-4o-mini"),
            help="必须是支持图片输入的多模态模型，例如 gpt-4o-mini、qwen-vl-max 等",
        )

st.title("📚 校园百事通")
st.caption("上传通知截图或 PDF，AI 自动整理时间、地点、报名截止与要点，并支持一键加入待办 / 追问细节。")

# 窄屏（手机）下允许指标数值换行，避免长日期被省略号截断
st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        [data-testid="stMetricValue"] { font-size: 1.5rem; white-space: normal; line-height: 1.3; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if demo_mode:
    if st.session_state.file_sig != DEMO_SIG:
        reset_for_new_file(DEMO_SIG)
        st.session_state.images = []
        # 预置 3 条待办，截图时侧边栏更饱满
        st.session_state.todos = [
            {"id": uuid.uuid4().hex, "name": a["event_name"], "deadline": a["deadline"]}
            for a in activities[:3]
        ]
    if st.session_state.get("demo_current") != demo_selected["event_name"]:
        # 切换示例通知时，清空上一份通知的问答记录
        st.session_state.demo_current = demo_selected["event_name"]
        st.session_state.chat = []
        st.session_state.api_messages = [{"role": "system", "content": QA_SYSTEM_PROMPT}]
    st.session_state.extracted = demo_selected
    st.info(
        f"演示模式：正在展示「{demo_selected['event_name']}」，"
        "左侧可切换其他示例通知，不会调用真实 API。"
    )
    uploaded = None
else:
    if st.session_state.file_sig == DEMO_SIG:  # 关闭演示模式，清理示例数据
        reset_for_new_file(None)
        st.session_state.images = []
        st.session_state.demo_current = None
    uploaded = st.file_uploader("上传校园通知（JPG / PNG / PDF）", type=["jpg", "jpeg", "png", "pdf"])

info = st.session_state.extracted

if uploaded is not None:
    raw = uploaded.getvalue()
    signature = hashlib.sha1(raw).hexdigest()

    if st.session_state.file_sig != signature:
        try:
            images, note = load_images(raw, uploaded.type or "")
        except Exception as exc:
            st.error(f"文件解析失败：{exc}")
            st.stop()
        reset_for_new_file(signature)
        st.session_state.images = images
        if note:
            st.warning(note)

    # ---- 预览 ----
    with st.expander("🖼 原始文件预览", expanded=False):
        for img in st.session_state.images:
            st.image(img, use_container_width=True)

    # ---- 提取 ----
    if not api_key:
        st.info("请先在左侧侧边栏填写 API Key，再开始识别。")
    elif st.session_state.extracted is None:
        with st.spinner("AI 正在阅读通知…"):
            try:
                client = get_client(api_key, base_url)
                st.session_state.extracted = extract_info(client, model, st.session_state.images)
                st.rerun()
            except Exception as exc:
                st.error(f"识别失败：{exc}")
    info = st.session_state.extracted

# --------------------------------------------------------------------------- #
# 结果展示
# --------------------------------------------------------------------------- #
if info:
    if info["error"]:
        st.warning(info["error"], icon="🖼️")
        st.caption("可以点下方的「🔄 重新识别」，或重新上传一张更清晰的通知截图。")
    else:
        st.subheader("📋 提取结果")
        with st.container(border=True):
            st.markdown(f"### {info['event_name']}")
            col_date, col_place, col_ddl = st.columns(3)
            col_date.metric("🗓 活动时间", info["date"])
            col_place.metric("📍 活动地点", info["location"])
            col_ddl.metric("⏰ 报名截止", info["deadline"])
            st.divider()
            st.markdown("**📝 主要内容**")
            st.write(info["summary"])

    add_col, retry_col = st.columns([3, 1])
    if not info["error"]:
        with add_col:
            if st.button("✅ 加入我的待办", type="primary", use_container_width=True):
                if add_todo(info):
                    st.success("已加入待办，可在左侧边栏查看。")
                else:
                    st.info("这条活动已经在待办里了。")
    with retry_col:
        if st.button("🔄 重新识别", use_container_width=True):
            st.session_state.extracted = None
            st.session_state.chat = []
            st.session_state.api_messages = [{"role": "system", "content": QA_SYSTEM_PROMPT}]
            st.rerun()

    with st.expander("查看原始 JSON"):
        st.json(info)

# --------------------------------------------------------------------------- #
# AI 问答
# --------------------------------------------------------------------------- #
st.subheader("💬 就这份通知提问")

if not info or info["error"]:
    st.caption("识别成功后，这里可以针对通知内容追问（例：需要自带电脑吗？截止到几号？）。")
else:
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])

    question = st.chat_input("输入你的问题，例如：报名需要准备什么材料？")
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("正在思考…"):
                try:
                    if demo_mode:
                        answer = mock_answer(question, st.session_state.extracted)
                    elif not api_key:
                        raise RuntimeError("请先在左侧侧边栏填写 API Key。")
                    else:
                        answer = ask_ai(get_client(api_key, base_url), model, question)
                    st.markdown(answer)
                    st.session_state.chat.append({"role": "assistant", "content": answer})
                except Exception as exc:
                    st.error(f"回答失败：{exc}")

# --------------------------------------------------------------------------- #
# 侧边栏：待办列表（放在最后渲染，点击「加入我的待办」后同一次运行即可看到新条目）
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.divider()
    st.subheader("✅ 我的待办")
    if not st.session_state.todos:
        st.caption("暂无待办，识别通知后点击「加入我的待办」即可。")
    else:
        for todo in st.session_state.todos:
            with st.container(border=True):
                st.markdown(f"**{todo.get('name', '未命名活动')}**")
                st.caption(f"报名截止：{todo.get('deadline', '未提及')}")
        if st.button("🧹 清空待办", use_container_width=True):
            st.session_state.todos = []
            st.rerun()
