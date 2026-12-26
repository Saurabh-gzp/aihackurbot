import os, re, time, threading, html, json, requests, traceback
from datetime import datetime, timezone, timedelta
from pymongo import MongoClient

BOT_TOKEN = os.environ["BOT_TOKEN"]
ADMIN_ID = int(os.environ["ADMIN_ID"])
MONGO_URI = os.environ["MONGO_URI"]
TG = f"https://api.telegram.org/bot{BOT_TOKEN}"

db = MongoClient(MONGO_URI)["deepseek_bot"]
apis = db["apis"]          # {name, base_url, api_key, model, priority, enabled}
history = db["history"]    # {user_id, role, content, ts}
users = db["users"]
admin_state = db["admin_state"]  # owner-only add/change API flow state
config = db["config"]
allowed_chats = db["allowed_chats"]
usage = db["usage"]        # per-provider-call log for stats (TTL 30d)
MAX_FILE_BYTES = 2 * 1024 * 1024  # owner rule: never process files >2MB
MEDIA_RETENTION_SECS = 3600       # user media/file history purged after 1h
user_apis = db["user_apis"]  # per-user BYOK APIs {user_id,name,base_url,api_key,model,caps,enabled}  # groups/channels owner added bot to
DEFAULT_SYSTEM = "You are a helpful AI assistant. Be direct and useful."

def _make_session():
    s = requests.Session()  # pooled connections: TG drafts + providers reuse TLS
    adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=50)
    s.mount("https://", adapter); s.mount("http://", adapter)
    return s

SESSION = _make_session()
_session_lock = threading.Lock()

def _recreate_session(reason=""):
    """Replace the pooled SESSION after repeated disconnects: a pooled
    connection the remote end has dropped can keep failing from the pool,
    a fresh session forces new TLS connections. Other threads look SESSION
    up at call time, so they pick the new one up automatically."""
    global SESSION
    with _session_lock:
        old, SESSION = SESSION, _make_session()
    try:
        old.close()
    except Exception:
        pass
    print("SESSION recreated", reason)
    return SESSION

_cfg_cache = {}  # key -> (value, ts); config read on every message, cache 30s
_MISSING = object()
def _cached(key, loader):
    hit = _cfg_cache.get(key)
    if hit and time.time() - hit[1] < 30:
        return hit[0]
    v = loader()
    _cfg_cache[key] = (v, time.time())
    return v

def get_system_prompt():
    return _cached("sysprompt", lambda:
        (config.find_one({"_id": "system_prompt"}) or {}).get("text") or DEFAULT_SYSTEM)

def set_system_prompt(text):
    config.update_one({"_id": "system_prompt"}, {"$set": {"text": text}}, upsert=True)
    _cfg_cache["sysprompt"] = (text or DEFAULT_SYSTEM, time.time())

# Image models (/images/generations) have NO system role — only a prompt
# field. The chat system prompt is therefore NOT sent to image calls by
# default (persona/format rules would break generation and can trip the
# provider safety filter). Owner can set a separate image style/instruction
# text that is prepended to every image prompt, and optionally also prepend
# the main chat system prompt (OFF by default, capped).
IMG_SYS_MAX = 1000  # max chars prepended to an image prompt

def get_image_system_prompt():
    return (cfg("image_system_prompt", "") or "").strip()

def image_use_main_prompt():
    return bool(cfg("image_use_main_prompt", False))

# 🎨 Image settings (owner panel). SenseNova official image params:
# size "2048x2048" style (multiples of 32, 512-4096, aspect <= 3:1,
# 2K/4K), watermark=false = no watermark (free beta),
# prompt_extend=true = provider-side prompt optimization (their default),
# response_format url (24h) or b64_json. These params are ONLY sent to
# SenseNova bases — other providers may reject unknown fields.
IMAGE_SIZES = [  # (key, label, size value or None=auto)
    ("auto", "Auto", None),
    ("sq", "1:1 2048×2048", "2048x2048"),
    ("wide", "16:9 2048×1152", "2048x1152"),
    ("tall", "9:16 1152×2048", "1152x2048"),
    ("p23", "2:3 1280×1920", "1280x1920"),
    ("l32", "3:2 1920×1280", "1920x1280"),
    ("4k", "4K 4096×4096", "4096x4096"),
]

def image_size_choice():
    """(key, label, size|None) for the owner's chosen image size."""
    key = cfg("image_size", "auto")
    for k, label, size in IMAGE_SIZES:
        if k == key:
            return k, label, size
    return IMAGE_SIZES[0]

def image_watermark_on():
    """Default OFF = no watermark (watermark=false always sent)."""
    return bool(cfg("image_watermark", False))

def image_prompt_extend_on():
    """SenseNova prompt_extend (their own prompt optimization), default ON."""
    return bool(cfg("image_prompt_extend", True))

def _is_sensenova_base(base):
    return "sensenova" in (base or "").lower()

def _sensenova_image_params(base, editing=False):
    """Official SenseNova image params, or {} for other providers.
    watermark is ALWAYS sent (false unless owner turned it ON)."""
    if not _is_sensenova_base(base):
        return {}
    _key, _label, size = image_size_choice()
    params = {"watermark": image_watermark_on(),
              "prompt_extend": image_prompt_extend_on(),
              "response_format": "b64_json"}
    if size:
        params["size"] = size
    elif editing:
        params["size"] = "auto"  # official edits shape; generations omits
    return params

def effective_image_prompt(prompt):
    """User image prompt with owner style/instructions prepended."""
    parts = []
    if image_use_main_prompt():
        parts.append(get_system_prompt().strip())
    img_sys = get_image_system_prompt()
    if img_sys:
        parts.append(img_sys)
    prefix = "\n".join(p for p in parts if p)[:IMG_SYS_MAX].strip()
    return f"{prefix}\n{prompt}" if prefix else prompt

LANGUAGES = {
    "en": ("🇬🇧 English",
           "Always reply in English. Only switch language if the user explicitly asks for another language."),
    "hi": ("🇮🇳 Hindi",
           "Always reply in Hindi written in Devanagari script. Only switch language if the user explicitly asks for another language."),
    "hinglish": ("💬 Hinglish",
                 "Always reply in Hinglish: Hindi written in Roman/English letters, casual and friendly. "
                 "Only switch language if the user explicitly asks for another language."),
    "auto": ("🌐 Auto",
             "Reply in the same language the user writes in. Short greetings like 'hi', 'hello', 'hey' "
             "or /start must always get an English reply. Never reply in Turkish unless the user writes in Turkish."),
}
DEFAULT_LANG = "en"

FORMAT_RULES = (
    "[Formatting rules — these control ONLY the output format. The persona, "
    "content and behaviour instructions above still fully apply, but any "
    "output-format markers/tags in them are overridden by these rules]\n"
    "- IGNORE any format markers or tags in the instructions above (such as "
    "<R>, </R>, <response>, JSON wrappers or similar). Never output <R> or any "
    "such tag/marker, not even at line starts. Reply in plain "
    "Telegram-friendly Markdown only.\n"
    "- Short paragraphs, blank line between them.\n"
    "- NEVER use Markdown tables (no | pipe | rows |). Use bullet lists instead: "
    "'- **Name** — description' per line.\n"
    "- Headings: use **Bold heading** on its own line (or ## heading). No HTML tags, "
    "no markers like <R>, <response> or <answer> anywhere in the reply.\n"
    "- Code: ALWAYS in fenced blocks with the language, e.g. ```python ... ```. "
    "Never use triple single-quotes for code, never dump raw code as plain text. "
    "Short names/commands/values in `inline code`.\n"
    "- Lists with '- ' or '1. '; bold with **text**, italic with *text*, "
    "links as [text](https://example.com).\n"
    "- Keep formatting light for short answers: plain sentences, no headings or "
    "lists unless they genuinely help. No excessive emoji."
)

def provider_use_system_prompt(api):
    """Per-provider toggle (owner panel 🧠 System Prompt). Stored as
    "use_system_prompt" on the provider's key docs; missing/None = ON
    (default for every existing and new provider)."""
    return (api or {}).get("use_system_prompt", True) is not False

def system_prompt(lang, use_owner_prompt=True):
    rule = LANGUAGES.get(lang, LANGUAGES[DEFAULT_LANG])[1]
    if not use_owner_prompt:
        # Provider toggle OFF: drop ONLY the owner's custom system prompt
        # text; language rule + format rules still apply so replies stay
        # in the user's language and Telegram-friendly.
        return f"{rule}\n\n{FORMAT_RULES}"
    return f"{get_system_prompt()}\n\n{rule}\n\n{FORMAT_RULES}"

def msgs_for_provider(msgs, lang, api):
    """Copy of msgs with the system message rebuilt for THIS provider's
    🧠 toggle. Called per attempt, so a fallback to another provider
    always matches that provider's ON/OFF state."""
    sys_msg = {"role": "system",
               "content": system_prompt(lang, provider_use_system_prompt(api))}
    if msgs and msgs[0].get("role") == "system":
        return [sys_msg] + list(msgs[1:])
    return [sys_msg] + list(msgs)

_lang_cache = {}
def user_lang(user_id):
    hit = _lang_cache.get(user_id)
    if hit and time.time() - hit[1] < 60:
        return hit[0]
    try:
        u = users.find_one({"user_id": user_id}) or {}
    except Exception:
        return DEFAULT_LANG
    lang = u.get("lang", DEFAULT_LANG)
    _lang_cache[user_id] = (lang, time.time())
    return lang

def _mask_long(m):
    """Mask a 32+ char token only if it actually looks like a key:
    mixed upper+lower+digit, or long hex. Plain lowercase snake_case /
    hyphenated identifiers (model names, error codes) stay readable."""
    s = m.group(0)
    if re.fullmatch(r"[0-9a-fA-F]{32,}", s):
        return "***"
    if (any(c.isupper() for c in s) and any(c.islower() for c in s)
            and any(c.isdigit() for c in s)):
        return "***"
    return s

def scrub(text):
    """Remove actual keys/tokens before logging or alerting owner,
    but keep error text readable."""
    t = str(text)
    if BOT_TOKEN:
        t = t.replace(BOT_TOKEN, "***")
    # Telegram bot-token shape anywhere (e.g. inside request URLs)
    t = re.sub(r"\b\d{6,}:[A-Za-z0-9_\-]{30,}\b", "***", t)
    # Known key prefixes
    t = re.sub(r"(sk[-_]|ghp_|gho_|github_pat_|rnd_|mp__|fm_live_|fk_|hf_|gsk_|"
               r"pplx-|xai-|AIza|AKIA|glpat-|Bearer\s+)[A-Za-z0-9_\-\.]{8,}",
               r"\1***", t)
    # key=value / "api_key": "value" style assignments
    t = re.sub(r"((?:api[_-]?key|access[_-]?token|auth|password|secret)"
               r"[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]{8,}", r"\1***", t, flags=re.I)
    # Generic long tokens: only mask key-looking ones (see _mask_long)
    t = re.sub(r"\b[A-Za-z0-9_\-]{32,}\b", _mask_long, t)
    return t[:600]

_alert_lock = threading.Lock()
_alert_last = {}       # throttle key -> last sent ts
_alert_suppressed = {} # throttle key -> count suppressed since last sent
def owner_alert(where, detail, code="", throttle_key=None, window=600):
    """DM owner about an error. Throttled per key (default where+code) so an
    outage sends 1 alert/10min + suppressed count, never spam. Never raises:
    if Telegram itself is down the alert just prints and is dropped."""
    try:
        key = throttle_key or f"{where}|{code}"
        now = time.time()
        with _alert_lock:
            if now - _alert_last.get(key, 0) < window:
                _alert_suppressed[key] = _alert_suppressed.get(key, 0) + 1
                return
            suppressed = _alert_suppressed.pop(key, 0)
            _alert_last[key] = now
        ist = datetime.fromtimestamp(now, timezone(timedelta(hours=5, minutes=30)))
        text = (f"🚨 Error\nWhere: {where}\n"
                + (f"Code: {code}\n" if code else "")
                + f"Detail: {scrub(detail)}\nTime: {ist:%d %b %H:%M:%S} IST"
                + (f"\n(+{suppressed} similar suppressed)" if suppressed else ""))
        SESSION.post(f"{TG}/sendMessage",
                     json={"chat_id": ADMIN_ID, "text": text[:3900]}, timeout=15)
    except Exception as e:
        print("owner_alert failed (dropped):", scrub(e))

_BENIGN_TG = ("message is not modified", "query is too old",
              "message to delete not found", "message to edit not found")
def tg(method, **kw):
    for attempt in (1, 2):
        try:
            r = SESSION.post(f"{TG}/{method}", json=kw, timeout=30).json()
        except Exception as e:
            print("TG error", method, scrub(e))
            owner_alert(f"Telegram API {method}", e, code="network")
            return {}
        if r.get("ok"):
            return r
        code = r.get("error_code")
        desc = str(r.get("description", ""))
        if code == 429 and attempt == 1:
            wait = min(int((r.get("parameters") or {}).get("retry_after", 3)), 30)
            time.sleep(wait)
            continue
        if not any(b in desc.lower() for b in _BENIGN_TG):
            owner_alert(f"Telegram API {method}", desc, code=code)
        return r
    return {}

_STRAY_TAG_RE = re.compile(
    r"</?\s*(?:R|response|answer|output|result|reply|final|final_answer|"
    r"assistant|system|user|human)\s*/?>|<\|[^|>]{1,30}\|>", re.I)

def _strip_stray_tags(text):
    """Remove model artifact tags (<R>, <response>, <|im_end|>...) outside
    fenced code blocks, where such text may be legitimate code."""
    parts = re.split(r"(```[^\n]*\n.*?(?:```|\Z)|~~~[^\n]*\n.*?(?:~~~|\Z)"
                     r"|'''[^\n]*\n.*?(?:'''|\Z))", text, flags=re.S)
    return "".join(part if i % 2 else _STRAY_TAG_RE.sub("", part)
                   for i, part in enumerate(parts))

def _table_cells(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]

def _is_table_row(line):
    s = line.strip()
    return s.startswith("|") and s.count("|") >= 2

def _is_table_sep(line):
    cells = [c for c in _table_cells(line) if c]
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", ""))
                               for c in cells)

def _tables_to_bullets(text):
    """Telegram HTML has no tables: turn Markdown tables into bullet lines.
    Header row dropped, each row -> '• **First** — rest · rest'."""
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        if not _is_table_row(lines[i]):
            out.append(lines[i]); i += 1; continue
        group = []
        while i < len(lines) and _is_table_row(lines[i]):
            group.append(lines[i]); i += 1
        if len(group) > 1 and _is_table_sep(group[1]):
            group = group[2:]  # header + separator
        else:
            group = [g for g in group if not _is_table_sep(g)]
        for row in group:
            cells = [c for c in _table_cells(row)]
            while cells and not cells[0]:
                cells.pop(0)
            if not cells:
                continue
            first = re.sub(r"^\*\*(.*)\*\*$", r"\1", cells[0])
            first = re.sub(r"^__(.*)__$", r"\1", first)
            rest = " · ".join(c for c in cells[1:] if c)
            out.append(f"• **{first}** — {rest}" if rest else f"• **{first}**")
    return "\n".join(out)

def md_to_html(text):
    if not text:
        return ""
    stash = []
    def keep(html_frag):
        stash.append(html_frag)
        return f"\x00{len(stash)-1}\x00"
    def code_frag(lang, code):
        lang = re.sub(r"[^\w+-]", "", lang or "") or "text"
        return keep(f'<pre><code class="language-{lang}">'
                    f'{html.escape(code.strip("\n"))}</code></pre>')
    t = text
    # Fenced code first (``` / ~~~ / '''), stashed so formatting inside stays
    # literal and hashtags/HTML in code are never linkified or parsed.
    for fence in ("```", "~~~", "'''"):
        t = re.sub(re.escape(fence) + r"[ \t]*([\w+-]*)[^\n]*\n(.*?)" + re.escape(fence),
                   lambda m: code_frag(m.group(1), m.group(2)), t, flags=re.S)
    t = re.sub(r"```([^`\n]+)```", lambda m: code_frag("text", m.group(1)), t)
    # Unclosed fence (streaming partial / truncated reply): rest is code.
    t = re.sub(r"(?:```|~~~|''')[ \t]*([\w+-]*)[^\n]*\n(.*)\Z",
               lambda m: code_frag(m.group(1), m.group(2)), t, flags=re.S)
    t = _strip_stray_tags(t)
    t = _tables_to_bullets(t)
    t = re.sub(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$", "────────────", t, flags=re.M)
    t = re.sub(r"^([ \t]*)[-*][ \t]+", r"\1• ", t, flags=re.M)
    t = html.escape(t)
    t = re.sub(r"`([^`\n]+)`", lambda m: keep(f"<code>{m.group(1)}</code>"), t)
    t = re.sub(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)",
               lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', t)
    t = re.sub(r"\*\*\*([^\n]+?)\*\*\*", r"<b><i>\1</i></b>", t)
    t = re.sub(r"\*\*([^\n]+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"__([^\n]+?)__", r"<b>\1</b>", t)
    t = re.sub(r"~~([^~\n]+)~~", r"<s>\1</s>", t)
    t = re.sub(r"(?<!\w)\*([^\*\n]+)\*(?!\w)", r"<i>\1</i>", t)
    t = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"<i>\1</i>", t)
    t = re.sub(r"^#{1,6}[ \t]+(.+?)[ \t]*#*$",
               lambda m: "<b>" + re.sub(r"</?b>", "", m.group(1)) + "</b>",
               t, flags=re.M)
    # Merge consecutive > lines into one blockquote.
    out, quote = [], []
    for line in t.split("\n"):
        m = re.match(r"^&gt;[ \t]?(.*)$", line)
        if m:
            quote.append(m.group(1)); continue
        if quote:
            out.append("<blockquote>" + "\n".join(quote) + "</blockquote>"); quote = []
        out.append(line)
    if quote:
        out.append("<blockquote>" + "\n".join(quote) + "</blockquote>")
    t = "\n".join(out)
    return re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], t)

def split_chunks(text, limit=3900):
    """Split on paragraph/line/word boundaries instead of mid-word."""
    chunks, rest = [], text
    while len(rest) > limit:
        cut = max(rest.rfind("\n\n", 0, limit), rest.rfind("\n", 0, limit),
                  rest.rfind(" ", 0, limit))
        if cut < limit // 2:
            cut = limit
        chunk, rest = rest[:cut].rstrip(), rest[cut:].lstrip("\n ")
        fences = re.findall(r"^```[ \t]*([\w+-]*)", chunk, flags=re.M)
        if len(fences) % 2:  # split inside a code block: close + reopen
            chunk += "\n```"
            rest = f"```{fences[-1]}\n" + rest
        chunks.append(chunk)
    if rest:
        chunks.append(rest)
    return chunks or [text]

def send(chat_id, text, reply_markup=None):
    # Very long replies with code: send code as file, text summary in chat
    if len(text) > 6000 and "```" in text:
        import io
        blocks = re.findall(r"```[ \t]*(\w*)[ \t]*\n?(.*?)```", text, flags=re.S)
        intro = re.sub(r"```.*?```", "", text, flags=re.S).strip()[:3000]
        ext = {"html": "html", "python": "py", "javascript": "js", "js": "js",
               "css": "css", "java": "java", "c": "c", "cpp": "cpp", "json": "json"}
        for i, (lang, code) in enumerate(blocks[:3]):
            SESSION.post(f"{TG}/sendDocument",
                data={"chat_id": chat_id, "caption": f"📄 Code file {i+1} ({lang or 'text'})"},
                files={"document": (f"code-{i+1}.{ext.get(lang.lower(),'txt')}",
                                    io.BytesIO(code.strip().encode()), "text/plain")},
                timeout=30)
        text = intro or "📄 Code file sent above 👆"
    last = None
    for i, chunk in enumerate(split_chunks(text, 4000)):
        kw = {"chat_id": chat_id, "text": md_to_html(chunk), "parse_mode": "HTML",
              "link_preview_options": {"is_disabled": True}}
        if reply_markup and i == 0:
            kw["reply_markup"] = reply_markup
        r = tg("sendMessage", **kw)
        if not r.get("ok"):
            kw.pop("parse_mode"); kw["text"] = chunk
            r = tg("sendMessage", **kw)
        last = r
    return last

def deliver_reply(chat_id, question, reply, reply_markup=None):
    """Full reply in chat (split into parts if >1 message).
    If it does not fit in one message, also send complete reply as .txt
    named from the first 4 words of the question."""
    import io
    chunks = split_chunks(reply, 3900)
    for i, chunk in enumerate(chunks):
        label = f"📄 Part {i+1}/{len(chunks)}\n\n" if len(chunks) > 1 else ""
        kw = {"chat_id": chat_id, "text": md_to_html(label + chunk), "parse_mode": "HTML",
              "link_preview_options": {"is_disabled": True}}
        if reply_markup and i == len(chunks) - 1:
            kw["reply_markup"] = reply_markup
        r = tg("sendMessage", **kw)
        if not r.get("ok"):
            kw.pop("parse_mode"); kw["text"] = label + chunk
            tg("sendMessage", **kw)
    if len(reply) > 3900:
        words = [re.sub(r'[/\\:*?"<>|\x00-\x1f]', "", w).strip(".,!?;()[]{}")
                 for w in (question or "").split()]
        words = [w for w in words if w][:4]
        fname = ((" ".join(words) or "response")[:60].strip() or "response") + ".md"
        SESSION.post(f"{TG}/sendDocument",
            data={"chat_id": chat_id, "caption": "📄 Complete response"},
            files={"document": (fname, io.BytesIO(reply.encode()), "text/markdown")},
            timeout=60)

def send_rich(chat_id, markdown, reply_markup=None):
    """Bot API 10.1 rich message (headings/lists/tables), fallback to plain send."""
    kw = {"chat_id": chat_id, "rich_message": {"markdown": markdown}}
    if reply_markup:
        kw["reply_markup"] = reply_markup
    r = tg("sendRichMessage", **kw)
    if not r.get("ok"):
        return send(chat_id, markdown, reply_markup=reply_markup)
    return r

def edit_or_send(chat_id, text, reply_markup=None, message_id=None):
    if message_id:
        kw={"chat_id":chat_id,"message_id":message_id,"text":md_to_html(text[:4000]),
            "parse_mode":"HTML","link_preview_options":{"is_disabled":True}}
        if reply_markup: kw["reply_markup"]=reply_markup
        r=tg("editMessageText",**kw)
        if r.get("ok") or "message is not modified" in str(r.get("description","")):
            return
    send(chat_id,text,reply_markup=reply_markup)

def menu_keyboard(user_id):
    rows = [[{"text": "⚙️ Settings"}, {"text": "🧹 Reset Chat"}],
            [{"text": "❓ Help"}]]
    if user_id == ADMIN_ID:
        rows.append([{"text": "👑 Admin Panel"}])
    return {"keyboard": rows, "resize_keyboard": True, "is_persistent": True}

def settings_markup(current):
    rows, row = [], []
    for code, (label, _) in LANGUAGES.items():
        mark = "✅ " if code == current else ""
        row.append({"text": mark + label, "callback_data": f"lang:{code}"})
        if len(row) == 2:
            rows.append(row); row = []
    if row:
        rows.append(row)
    return {"inline_keyboard": rows}

def send_settings(chat_id, user_id, message_id=None):
    current = user_lang(user_id)
    markup = settings_markup(current)
    markup["inline_keyboard"].append(
        [{"text": "🤖 Model", "callback_data": "model", "style": "primary"},
         {"text": "🔌 My AI (Own API)", "callback_data": "myai", "style": "success"}])
    edit_or_send(chat_id,
         f"⚙️ Settings\n\n🌐 Language: {LANGUAGES[current][0]}"
         "\n\n🎨 /create prompt — create image",
         reply_markup=markup, message_id=message_id)

def send_model_switcher(chat_id, user_id, message_id=None, page=0):
    """🤖 Model switcher. Regular users: only models shown to users.
    Owner: ALL models of every ON provider, hidden ones marked 🔒
    (owner-only) and selectable. Paginated (owner list can be long)."""
    entries = switcher_entries(user_id)
    pref = (users.find_one({"user_id": user_id}, {"model_pref": 1}) or {}).get("model_pref")
    if not entries:
        return edit_or_send(chat_id,
            "🤖 Model\n\nNo models available to switch yet.",
            reply_markup={"inline_keyboard": [[
                {"text": "⬅️ Settings", "callback_data": "settings"}]]},
            message_id=message_id)
    per_page = 10
    pages = max(1, (len(entries) + per_page - 1) // per_page)
    page = min(max(page, 0), pages - 1)
    keys = [f"{e['base']}|{e['model']}" for e in entries]
    rows = [[{"text": ("✅ " if pref not in keys else "") + "✨ Auto (default)",
              "callback_data": "model:set:auto"}]]
    for i, e in enumerate(entries[page * per_page:(page + 1) * per_page],
                          start=page * per_page):
        lock = "🔒 " if e.get("hidden") else ""
        label = f"{lock}{PURPOSE_ICON[e['purpose']]} {e['provider']} • {e['display']}"
        rows.append([{"text": ("✅ " if pref == keys[i] else "") + label[:55],
                      "callback_data": f"model:set:{i}"}])
    nav = []
    if page > 0:
        nav.append({"text": "⬅️ Prev", "callback_data": f"model:page:{page - 1}"})
    if page < pages - 1:
        nav.append({"text": "Next ➡️", "callback_data": f"model:page:{page + 1}"})
    if nav:
        rows.append(nav)
    rows.append([{"text": "⬅️ Settings", "callback_data": "settings"}])
    owner_note = ("\n🔒 = hidden from users, owner-only. You see every model "
                  "of every ON provider."
                  if user_id == ADMIN_ID else "")
    edit_or_send(chat_id,
        "🤖 Model"
        + (f"\n{len(entries)} models • page {page + 1}/{pages}" if pages > 1 else "")
        + owner_note,
        reply_markup={"inline_keyboard": rows}, message_id=message_id)

def myai_groups(user_id):
    return group_apis(list(user_apis.find({"user_id": user_id})))

def myai_group_of(user_id, name):
    a = user_apis.find_one({"user_id": user_id, "name": name})
    if not a:
        return []
    return list(user_apis.find({"user_id": user_id, "base_url": a["base_url"],
                                "model": a["model"]}))

def send_myai(chat_id, user_id, message_id=None):
    rows = []
    for g in myai_groups(user_id):
        first = g[0]
        icon = "🟢" if any(a.get("enabled") for a in g) else "🔴"
        rows.append([{"text": f"{icon} {provider_name(first['name'])} — {first['model']} • {len(g)} keys"[:60],
                      "callback_data": f"myai:prov:{first['name']}"}])
    rows.append([{"text": "➕ Add My API", "callback_data": "myai:add", "style": "success"}])
    rows.append([{"text": "⬅️ Settings", "callback_data": "settings"}])
    edit_or_send(chat_id,
        "🔌 **My AI**",
        reply_markup={"inline_keyboard": rows}, message_id=message_id)

def send_myai_provider_detail(chat_id, user_id, name, message_id=None):
    g = myai_group_of(user_id, name)
    if not g:
        return edit_or_send(chat_id, "❌ API not found.", message_id=message_id)
    first = g[0]
    on = sum(1 for a in g if a.get("enabled"))
    key_rows = [[{"text": f"{'🟢' if a.get('enabled') else '🔴'} Key {i} {mask_key(a['api_key'])}",
                  "callback_data": f"myai:keytoggle:{a['name']}"},
                 {"text": "🗑", "callback_data": f"myai:keydel:{a['name']}"}]
                for i, a in enumerate(g, 1)]
    edit_or_send(chat_id,
        f"🔌 {provider_name(first['name'])}\n"
        f"Model: {first['model']}\nBase URL: {first['base_url']}\n"
        f"Keys: {on}/{len(g)} enabled (bot rotates them automatically)\n"
        f"🧩 {', '.join(CAP_ICON[c] for c in api_caps(first))}\n"
        f"🧠 System Prompt: {'✅ ON' if provider_use_system_prompt(first) else '❌ OFF'}\n\n"
        "Tap a key to enable/disable it. 🗑 deletes that key.",
        reply_markup={"inline_keyboard": [
            *key_rows,
            [{"text": "➕ Add Key", "callback_data": f"myai:addkey:{first['name']}", "style": "success"}],
            [{"text": "🧪 Test", "callback_data": f"myai:test:{first['name']}", "style": "primary"},
             {"text": "🤖 Change Model", "callback_data": f"myai:models:{first['name']}", "style": "primary"}],
            [{"text": "🔴 Disable All" if on else "🟢 Enable All",
              "callback_data": f"myai:toggle:{first['name']}"},
             {"text": "🗑 Delete Provider", "callback_data": f"myai:del:{first['name']}", "style": "danger"}],
            [{"text": f"🧠 System Prompt: {'✅ ON' if provider_use_system_prompt(first) else '❌ OFF'}",
              "callback_data": f"myai:sysptoggle:{first['name']}"}],
            [{"text": "⬅️ My AI", "callback_data": "myai"}]]},
        message_id=message_id)

def send_myai_detail(chat_id, user_id, name, message_id=None):
    # old flat-list buttons land on the provider page now
    send_myai_provider_detail(chat_id, user_id, name, message_id=message_id)

def _as_text(v):
    """Universal content extractor: str / list of parts / dict (all providers)."""
    if not v:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return "".join(_as_text(p) for p in v)
    if isinstance(v, dict):
        for k in ("text", "content", "output_text", "value"):
            if v.get(k):
                return _as_text(v[k])
        return ""
    return str(v)

def _split_parts(v):
    """(content, reasoning) from a content-parts list. Some providers
    (Raon/Krafton-style, Anthropic-compat) put thinking in typed parts
    inside content instead of a separate reasoning field."""
    if not isinstance(v, list):
        return _as_text(v), ""
    content, reason = [], []
    for p in v:
        if isinstance(p, dict) and str(p.get("type") or "").lower() in (
                "thinking", "reasoning", "thought", "analysis",
                "reasoning_content", "redacted_thinking"):
            reason.append(_as_text(p))
        else:
            content.append(_as_text(p))
    return "".join(content), "".join(reason)

def extract_delta(payload):
    """(content, reasoning) from any OpenAI-compatible stream chunk:
    OpenAI, DeepSeek, Gemini, Claude-compat, Cohere, Qwen, Groq, OpenRouter,
    Raon... Content may hide in text/output_text/refusal or typed parts;
    reasoning in reasoning_content/reasoning/thinking/thought/analysis."""
    try:
        if not isinstance(payload, dict):
            return "", ""
        choice = (payload.get("choices") or [{}])[0] or {}
    except Exception:
        return "", ""
    d = choice.get("delta") or choice.get("message") or {}
    if not isinstance(d, dict):
        d = {}
    content, part_reason = _split_parts(d.get("content"))
    if not content:
        content = (_as_text(d.get("text")) or _as_text(d.get("output_text"))
                   or _as_text(choice.get("text"))
                   or _as_text(choice.get("output_text"))
                   or _as_text(d.get("refusal"))
                   or _as_text(payload.get("output_text")))
    # Anthropic-style top-level delta: {"delta": {"type": "text_delta", "text": ...}}
    if not content and isinstance(payload.get("delta"), dict):
        pd = payload["delta"]
        if "thinking" in str(pd.get("type") or ""):
            part_reason += _as_text(pd.get("thinking") or pd.get("text"))
        else:
            content = _as_text(pd.get("text"))
    reason = (_as_text(d.get("reasoning_content")) or _as_text(d.get("reasoning"))
              or _as_text(d.get("thinking")) or _as_text(d.get("thought"))
              or _as_text(d.get("reasoning_text")) or _as_text(d.get("analysis"))
              or part_reason)
    if not reason and isinstance(d.get("reasoning_details"), list):
        reason = "".join(_as_text(x.get("text") if isinstance(x, dict) else x)
                         for x in d["reasoning_details"])
    return content, reason

def _finish_reason(payload):
    try:
        return (payload.get("choices") or [{}])[0].get("finish_reason") or ""
    except Exception:
        return ""

_META_REASON = re.compile(
    r"^\s*(we need|i need|i should|i must|the user|the question|"
    r"let'?s think|thinking\b|reasoning\b|first,?\s+(i|we)\b|"
    r"to answer\b|this (is|seems) (a|an|the)\b|analysis\b|"
    r"the prompt|they (are|want|asked)|user (is|wants|asked))", re.I)

def reasoning_as_reply(reason, finish_reason=""):
    """Some models return HTTP 200 with content empty/null and the actual
    answer only in reasoning_content. Use it ONLY when there is no content
    at all and it looks like an answer, not chain-of-thought planning.
    A length-truncated reasoning blob is never an answer."""
    t = (reason or "").strip()
    if not t:
        return ""
    for tag in ("think", "thinking", "reasoning"):
        t = re.sub(rf"</?{tag}>", "", t, flags=re.I).strip()
    m = re.search(r"(?i)(?:final answer|answer|response)\s*:\s*(.+)$", t, flags=re.S)
    if m and m.group(1).strip():
        return clean_reply(m.group(1))
    if str(finish_reason).lower() in ("length", "max_tokens", "max_output_tokens"):
        return ""
    if len(t) > 4000 or _META_REASON.match(t):
        return ""
    if re.search(r"(?i)\b(the user is asking|we need to|i should respond|"
                 r"let me think|chain of thought)\b", t[:600]):
        return ""
    return clean_reply(t)

def extract_reply_text(payload):
    """Final reply text from a non-stream response: content first, then
    answer-looking reasoning when content is empty."""
    content, reason = extract_delta(payload)
    reply = clean_reply(content)
    if reply:
        return reply
    return reasoning_as_reply(reason, _finish_reason(payload))

STOPPED = set()
ACTIVE = {}  # user_id -> set of draft_ids currently generating
_rr = 0
_rr_own = 0
_req_counter = 0
_prov_fail = {}  # (req_id, base, kind) -> failure tracking for alerts
_prov_fail_lock = threading.Lock()

# ---------- Anti-spam / mass-message protection ----------
# Per-user sliding windows across ALL message types. Progressive cooldowns:
# 1st trigger 30s, repeat within 1h -> 5min, 3rd -> 30min + owner alert.
# Owner exempt; BYOK users get x2 thresholds. /stop always allowed.
_spam_lock = threading.Lock()
_spam = {}       # user_id -> {times, cb_times, strikes, cooldown_until}
_GEN_ACTIVE = {} # user_id -> set of generation slot tokens (max 2 concurrent)
_SPAM_MSG_10S, _SPAM_MSG_60S, _SPAM_CB_10S = 8, 20, 10
_SPAM_COOLDOWNS = (30, 300, 1800)

def antispam_on():
    try:
        return bool(cfg("antispam", True))
    except Exception:
        return True

def _spam_entry(user_id):
    e = _spam.get(user_id)
    if e is None:
        e = _spam[user_id] = {"times": [], "cb_times": [], "strikes": [],
                              "cooldown_until": 0}
        if len(_spam) > 5000:  # prune idle users, avoid memory leak
            now = time.time()
            for uid in [u for u, x in _spam.items()
                        if x["cooldown_until"] <= now
                        and not x["times"] and not x["cb_times"]
                        and (not x["strikes"] or x["strikes"][-1] < now - 3600)]:
                _spam.pop(uid, None)
    return e

def spam_check(user_id, kind="msg", now=None):
    """Returns (allowed, wait_seconds, level). level 0 = already in cooldown
    (stay silent), >=1 = just triggered (send one warning), None = allowed."""
    if not user_id or user_id == ADMIN_ID or not antispam_on():
        return True, 0, None
    now = time.time() if now is None else now
    mult = 2 if has_own_api(user_id) else 1
    with _spam_lock:
        e = _spam_entry(user_id)
        if e["cooldown_until"] > now:
            return False, int(e["cooldown_until"] - now) + 1, 0
        if kind == "cb":
            e["cb_times"] = [t for t in e["cb_times"] if now - t < 10]
            e["cb_times"].append(now)
            if len(e["cb_times"]) > _SPAM_CB_10S * mult:
                return False, 0, 0  # silent drop, no escalation for taps
            return True, 0, None
        e["times"] = [t for t in e["times"] if now - t < 60]
        e["times"].append(now)
        in10 = sum(1 for t in e["times"] if now - t < 10)
        if in10 > _SPAM_MSG_10S * mult or len(e["times"]) > _SPAM_MSG_60S * mult:
            e["strikes"] = [t for t in e["strikes"] if now - t < 3600]
            e["strikes"].append(now)
            level = len(e["strikes"])
            wait = _SPAM_COOLDOWNS[min(level, 3) - 1]
            e["cooldown_until"] = now + wait
            e["times"] = []
            return False, wait, level
        return True, 0, None

def throttled_count(now=None):
    now = time.time() if now is None else now
    with _spam_lock:
        return sum(1 for e in _spam.values() if e["cooldown_until"] > now)

def _fmt_wait(sec):
    return f"{sec}s" if sec < 120 else f"{round(sec / 60)} min"

def _spam_warn(chat_id, user_id, wait, level):
    if level and level >= 3:
        owner_alert("Anti-spam", f"User {user_id} hit spam limit 3 times "
                    f"in 1h — cooldown {_fmt_wait(wait)}",
                    throttle_key=f"spam|{user_id}")
    if chat_id:
        send(chat_id, f"⚠️ Slow down, you're sending too fast. "
                      f"Wait {_fmt_wait(wait)} and try again.")

def _gen_acquire(user_id):
    """Max 2 concurrent generations per user. Returns token or None."""
    if not user_id or user_id == ADMIN_ID or not antispam_on():
        return "exempt"
    with _spam_lock:
        slots = _GEN_ACTIVE.setdefault(user_id, set())
        if len(slots) >= 2:
            return None
        token = object()
        slots.add(token)
        return token

def _gen_release(user_id, token):
    if token in (None, "exempt"):
        return
    with _spam_lock:
        slots = _GEN_ACTIVE.get(user_id)
        if slots:
            slots.discard(token)
            if not slots:
                _GEN_ACTIVE.pop(user_id, None)

_GEN_CMDS = ("/create",)
def _is_generation_msg(msg, text):
    if (msg.get("photo") or msg.get("document") or msg.get("voice")
            or msg.get("audio") or msg.get("video") or msg.get("animation")
            or msg.get("video_note") or msg.get("sticker")):
        return True
    if not text:
        return False
    if text.startswith("/"):
        return text.split()[0].lower().split("@")[0] in _GEN_CMDS
    return True

def message_entry(msg):
    """Anti-spam gate + generation slot around handle(). Throttled messages
    never reach handle(): no free-prompt count, no AI call, no history."""
    user_id = (msg.get("from") or {}).get("id")
    chat_id = (msg.get("chat") or {}).get("id")
    text = (msg.get("text") or "").strip()
    if msg.get("chat", {}).get("type") in ("group", "supergroup", "channel"):
        # don't count group chatter the bot would ignore anyway
        text0 = (msg.get("text") or msg.get("caption") or "")
        replied = (msg.get("reply_to_message") or {}).get("from", {})
        if ("@aihackurbot" not in text0.lower() and not replied.get("is_bot")
                and msg.get("media_group_id") not in _ALBUMS):
            return handle(msg)  # album parts after the captioned one pass
    if user_id == ADMIN_ID and (msg.get("chat") or {}).get("type") == "private":
        try:
            if get_state(ADMIN_ID).get("step") in _BC_CAPTURE_STEPS:
                return handle(msg)  # broadcast compose: any media, no AI path
        except Exception:
            pass
    if text.split()[:1] and text.split()[0].lower().split("@")[0] == "/stop":
        return handle(msg)  # /stop always allowed, even in cooldown
    allowed, wait, level = spam_check(user_id, "msg")
    if not allowed:
        if level:  # warn once at trigger; silent during cooldown
            _spam_warn(chat_id, user_id, wait, level)
        return
    if msg.get("media_group_id") and (msg.get("photo") or msg.get("video")
                                      or msg.get("document")):
        # Album: collect all parts, answer ONCE (no gen slot held while
        # waiting, else part 3+ would hit the 2-concurrent limit).
        _album_add(msg)
        return
    token = None
    if _is_generation_msg(msg, text):
        token = _gen_acquire(user_id)
        if token is None:
            return send(chat_id, "⏳ Wait for the current reply to finish, or send /stop.")
    try:
        handle(msg)
    finally:
        _gen_release(user_id, token)

def callback_entry(cb):
    uid = (cb.get("from") or {}).get("id")
    data = cb.get("data", "")
    chat_id = ((cb.get("message") or {}).get("chat") or {}).get("id")
    if data == "regen":  # generation callbacks: message limits
        allowed, wait, level = spam_check(uid, "msg")
        if not allowed:
            tg("answerCallbackQuery", callback_query_id=cb["id"])
            if level:
                _spam_warn(chat_id, uid, wait, level)
            return
        token = _gen_acquire(uid)
        if token is None:
            return tg("answerCallbackQuery", callback_query_id=cb["id"],
                      text="⏳ Wait for the current reply, or send /stop.", show_alert=True)
        try:
            handle_callback(cb)
        finally:
            _gen_release(uid, token)
        return
    allowed, wait, level = spam_check(uid, "cb")
    if not allowed:
        return tg("answerCallbackQuery", callback_query_id=cb["id"])  # silent
    handle_callback(cb)

def guest_entry(msg):
    user_id = (msg.get("from") or {}).get("id")
    allowed, wait, level = spam_check(user_id, "msg")
    if not allowed:
        if level:
            _spam_warn(None, user_id, wait, level)
            gid = msg.get("guest_query_id")
            if gid:
                tg("answerGuestQuery", guest_query_id=gid, result={
                    "type": "article", "id": "spam", "title": "⚠️ Slow down",
                    "input_message_content": {"message_text":
                        f"⚠️ You're sending too fast. Wait {_fmt_wait(wait)}."}})
        return
    token = _gen_acquire(user_id)
    if token is None:
        return
    try:
        handle_guest(msg)
    finally:
        _gen_release(user_id, token)

def inline_entry(q):
    text = (q.get("query") or "").strip()
    if len(text) < 10 or not text.endswith("?"):
        return handle_inline(q)  # keystrokes the bot ignores don't count
    user_id = (q.get("from") or {}).get("id")
    allowed, wait, level = spam_check(user_id, "msg")
    if not allowed:
        if level:
            _spam_warn(None, user_id, wait, level)
            tg("answerInlineQuery", inline_query_id=q["id"], cache_time=0, results=[{
                "type": "article", "id": "spam", "title": "⚠️ Slow down",
                "description": f"Wait {_fmt_wait(wait)}",
                "input_message_content": {"message_text":
                    f"⚠️ You're sending too fast. Wait {_fmt_wait(wait)}."}}])
        return
    token = _gen_acquire(user_id)
    if token is None:
        return
    try:
        handle_inline(q)
    finally:
        _gen_release(user_id, token)



# ---------- Key cooldown + usage logging + stats ----------
def _api_coll(api):
    return user_apis if "user_id" in api else apis

def _api_filter(api):
    if api.get("_id") is not None:
        return {"_id": api["_id"]}
    f = {"name": api.get("name")}
    if "user_id" in api:
        f["user_id"] = api["user_id"]
    return f

def _drop_cooled(pool):
    """Skip keys in cooldown; if ALL are cooled, return all (better to try
    a cooled key than fail the user outright)."""
    now = time.time()
    fresh = [a for a in pool if (a.get("cooldown_until") or 0) <= now]
    return fresh or pool

def _usage_tokens(data):
    try:
        u = (data or {}).get("usage") or {}
        t = u.get("total_tokens")
        if t is None:
            t = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
        return int(t) or None
    except Exception:
        return None

def _provider_failure_alert(api, status, kind, detail, cooldown, now):
    """Record a provider failure for this request WITHOUT alerting yet.
    Owner is alerted only if the WHOLE request fails (all providers):
    _flush_provider_failures() at the overall-failure site. If a fallback
    provider succeeds, record_result(ok) discards the pending failures -
    no alert when the user still got a reply. Stats/usage logging is
    unaffected (record_result always logs). Unstamped calls (no request
    context, so no fallback tracking possible) keep the immediate alert."""
    prov = provider_name(api.get("name", "?"))
    if not api.get("_req_id"):
        owner_alert(f"Provider {prov} ({kind})",
                    f"key {api.get('name')} model {api.get('model')}: {detail or 'failed'}"
                    + (f" - key cooled {int(cooldown-now)}s" if cooldown else ""),
                    code=status or "network",
                    throttle_key=f"prov|{api.get('base_url')}|{status}")
        return
    key = (api["_req_id"], api.get("base_url"), kind)
    with _prov_fail_lock:
        if len(_prov_fail) > 200:  # prune stale trackers (crashed requests)
            for k in [k for k, v in _prov_fail.items() if now - v["ts"] > 3600]:
                _prov_fail.pop(k, None)
        tr = _prov_fail.setdefault(key, {"fails": 0, "models": [], "ts": now})
        tr["fails"] += 1
        tr["ts"] = now
        tr.update(prov=prov, kind=kind, status=status,
                  detail=detail or "failed", key_name=api.get("name"),
                  model=api.get("model"), base=api.get("base_url"),
                  cooled=int(cooldown - now) if cooldown else 0)
        if api.get("model") not in tr["models"]:
            tr["models"].append(api.get("model"))

def _discard_provider_failures(req_id):
    """Request succeeded via some provider: drop pending failure records
    so no provider alert fires for a request the user never noticed."""
    if not req_id:
        return
    with _prov_fail_lock:
        for k in [k for k in _prov_fail if k[0] == req_id]:
            _prov_fail.pop(k, None)

def _flush_provider_failures(req_id):
    """Overall request failure: now alert owner once per failed provider
    with the full attempt summary. Returns number of providers alerted."""
    if not req_id:
        return 0
    with _prov_fail_lock:
        pending = [_prov_fail.pop(k) for k in list(_prov_fail) if k[0] == req_id]
    for tr in pending:
        owner_alert(f"Provider {tr['prov']} ({tr['kind']}) - all models failed",
                    f"{tr['fails']} attempts, models tried: "
                    f"{', '.join(map(str, tr['models']))}. "
                    f"Last: key {tr['key_name']} model {tr['model']}: "
                    f"{tr['detail']}"
                    + (f" - key cooled {tr['cooled']}s" if tr.get("cooled") else ""),
                    code=tr.get("status") or "network",
                    throttle_key=f"prov|{tr.get('base')}|{tr['kind']}")
    return len(pending)

def record_result(api, ok, status, latency_ms, tokens=None, user_id=None,
                  kind="text", detail=""):
    """Update key health (cooldown) + log usage + alert owner on failure.
    Never raises - bookkeeping must not break a user reply."""
    try:
        now = time.time()
        if ok:
            # Fallback worked: pending provider failures for this request
            # must NOT alert the owner.
            _discard_provider_failures(api.get("_req_id"))
            if api.get("fail_count") or api.get("cooldown_until"):
                _api_coll(api).update_one(_api_filter(api),
                    {"$set": {"fail_count": 0, "cooldown_until": 0}})
        else:
            # Key-health: only auth/rate errors cool the KEY. Model-level
            # errors (404 model gone, 503 queue full for that model, 400,
            # empty 200) must not cool the key for other models.
            cooldown = 0
            if status == 429:
                cooldown = now + 60
            elif status in (401, 403):
                cooldown = now + 3600
            count_fail = status == 0 or ((status or 0) >= 500 and status != 503)
            fails = int(api.get("fail_count") or 0) + (1 if count_fail else 0)
            if count_fail and fails >= 3 and not cooldown:
                cooldown = now + 30
            if count_fail or cooldown:
                upd = {"fail_count": fails}
                if cooldown:
                    upd["cooldown_until"] = cooldown
                _api_coll(api).update_one(_api_filter(api), {"$set": upd})
            _provider_failure_alert(api, status, kind, detail, cooldown, now)
        usage.insert_one({
            "ts": now, "ts_dt": datetime.fromtimestamp(now, timezone.utc),
            "provider": provider_name(api.get("name", "?")),
            "key": api.get("name"), "model": api.get("model"),
            "ok": bool(ok), "status": status, "kind": kind,
            "latency_ms": int(latency_ms), "tokens": tokens,
            "detail": str(detail or "")[:300],
            "user_id": user_id})
    except Exception as e:
        print("record_result failed:", scrub(e))

def _ist_day_start():
    ist = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(ist)
    return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

def stats_text():
    """Owner stats. Safe when usage collection is empty/missing."""
    try:
        day = _ist_day_start(); week = day - 6 * 86400
        def agg(since):
            rows = list(usage.aggregate([
                {"$match": {"ts": {"$gte": since}}},
                {"$group": {"_id": None, "n": {"$sum": 1},
                            "ok": {"$sum": {"$cond": ["$ok", 1, 0]}},
                            "tok": {"$sum": {"$ifNull": ["$tokens", 0]}}}}]))
            return rows[0] if rows else {"n": 0, "ok": 0, "tok": 0}
        t, w = agg(day), agg(week)
        def pct(a):
            return f"{round(100 * a['ok'] / a['n'])}%" if a["n"] else "-"
        dau = len(usage.distinct("user_id", {"ts": {"$gte": day},
                                             "user_id": {"$ne": None}}))
        prov = list(usage.aggregate([
            {"$match": {"ts": {"$gte": day}}},
            {"$group": {"_id": "$provider", "n": {"$sum": 1},
                        "tok": {"$sum": {"$ifNull": ["$tokens", 0]}}}},
            {"$sort": {"n": -1}}, {"$limit": 8}]))
        keys = list(usage.aggregate([
            {"$match": {"ts": {"$gte": day}}},
            {"$group": {"_id": "$key", "n": {"$sum": 1},
                        "ok": {"$sum": {"$cond": ["$ok", 1, 0]}}}},
            {"$sort": {"n": -1}}, {"$limit": 10}]))
        cooled = apis.count_documents(
            {"enabled": True, "cooldown_until": {"$gt": time.time()}})
        lines = ["📊 Stats", "",
                 f"Today: {t['n']} calls, {pct(t)} ok, {t['tok']:,} tokens, {dau} active users",
                 f"7 days: {w['n']} calls, {pct(w)} ok, {w['tok']:,} tokens", ""]
        if prov:
            lines.append("Providers today:")
            lines += [f"• {p['_id']}: {p['n']} calls, {p['tok']:,} tok" for p in prov]
            lines.append("")
        if keys:
            lines.append("Top keys today:")
            lines += [f"• {k['_id']}: {k['n']} calls ({k['ok']} ok)" for k in keys]
            lines.append("")
        if not t["n"]:
            lines.append("No usage logged yet today.")
            lines.append("")
        lines.append(f"Users: {users.count_documents({})}  •  "
                     f"Messages: {history.count_documents({})}  •  "
                     f"APIs: {apis.count_documents({'enabled': True})}"
                     f"/{apis.count_documents({})} on"
                     + (f"  •  ❄️ {cooled} cooled" if cooled else "")
                     + f"\n🛡️ Anti-spam {'ON' if antispam_on() else 'OFF'}"
                     + (f"  •  {throttled_count()} user(s) throttled now"
                        if throttled_count() else ""))
        return "\n".join(lines)
    except Exception as e:
        owner_alert("Stats", e)
        return (f"📊 Stats\nUsers: {users.count_documents({})}\n"
                f"Messages: {history.count_documents({})}\n"
                f"APIs: {apis.count_documents({})}")

WAIT_MSGS = [
    "⏳ Please wait… there's a lot of rush right now. Trying another model…",
    "⏳ Still waiting — models are busy. Trying the next one…",
    "⏳ High rush right now, please hold on… switching model…",
    "⏳ Almost there — trying another model for you…",
]
def wait_text(tried, start):
    """Friendly user-facing waiting status. No provider/error details."""
    msg = WAIT_MSGS[min(max(tried - 1, 0), len(WAIT_MSGS) - 1)]
    elapsed = int(time.time() - start)
    if elapsed >= 15:
        msg += f" ({elapsed}s)"
    return msg


def ai_stream(chat_id, user_id, text, hist_key=None):
    """Stream reply via sendMessageDraft (Bot API 9.5), fallback to normal send.
    hist_key scopes history (group chats never see private history)."""
    hist_key = user_id if hist_key is None else hist_key
    hist = list(history.find({"user_id": hist_key},
                {"_id": 0, "role": 1, "content": 1}).sort("ts", 1))
    lang = user_lang(user_id)
    msgs = [{"role": "system", "content": system_prompt(lang)}]
    msgs += [{"role": h["role"], "content": h["content"]} for h in hist]
    msgs.append({"role": "user", "content": text})
    draft_id = (int(time.time() * 1000) * 1000 + user_id % 1000) % 2000000000
    STOPPED.discard(draft_id)
    ACTIVE.setdefault(user_id, set()).add(draft_id)
    tg("sendMessageDraft", chat_id=chat_id, draft_id=draft_id, text="", can_stop=True)
    def finish(reply):
        history.insert_many([
            {"user_id": hist_key, "role": "user", "content": text, "ts": time.time()},
            {"user_id": hist_key, "role": "assistant", "content": reply, "ts": time.time()}])
        users.update_one({"user_id": user_id},
            {"$set": {"last_prompt": text[:1000]}}, upsert=True)
        markup = {"inline_keyboard": [[
            {"text": "🔄 Regenerate", "callback_data": "regen", "style": "primary"},
            {"text": "📋 Copy", "copy_text": {"text": reply[:256]}, "style": "success"}]]}
        deliver_reply(chat_id, text, reply, reply_markup=markup)
        _discard_provider_failures(attempts[0].get("_req_id") if attempts else None)
        maybe_voice_reply(chat_id, user_id, reply)
        STOPPED.discard(draft_id)
        ACTIVE.get(user_id, set()).discard(draft_id)
        return True
    attempts = ordered_apis("text", user_id)
    tried = 0; req_start = time.time()
    def show_waiting():
        if tried < len(attempts):  # more models to try: tell user, no details
            tg("sendMessageDraft", chat_id=chat_id, draft_id=draft_id,
               text=wait_text(tried, req_start), can_stop=True)
    idx = 0
    while idx < len(attempts):
        api = attempts[idx]; idx += 1
        full = ""; tried += 1; t0 = time.time(); tok = None
        content_full = ""; reason_full = ""; finish_r = ""
        try:
            print("attempt", api.get("name"), api.get("model"), "sysprompt", provider_use_system_prompt(api), flush=True)
            with SESSION.post(api["base_url"].rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {api['api_key']}"},
                json={"model": api["model"], "messages": fit_history(msgs_for_provider(msgs, lang, api), api.get("context_length")), "stream": True},
                timeout=(10, 60), stream=True) as r:
                if r.status_code != 200:
                    body = scrub(r.text[:200])
                    print("provider", api.get("name"), "HTTP", r.status_code, body, flush=True)
                    record_result(api, False, r.status_code, (time.time()-t0)*1000,
                                  user_id=user_id, kind="text", detail=body)
                    show_waiting()
                    continue
                full, last_push = "", 0
                for line in r.iter_lines():
                    if draft_id in STOPPED:
                        break
                    if not line or not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                        delta, reason = extract_delta(chunk)
                        finish_r = _finish_reason(chunk) or finish_r
                        tok = _usage_tokens(chunk) or tok
                    except Exception:
                        continue
                    content_full += delta; reason_full += reason
                    if reason:
                        full = "<think>" + reason + "</think>" + full if "<think>" not in full else full.replace("</think>", reason + "</think>", 1)
                    full += delta
                    if full.strip() and (time.time() - last_push > 0.35 or (reason and last_push == 0)):
                        think, shown = split_thinking(full)
                        parts = []
                        if think:
                            parts.append("<blockquote expandable>🤔 <i>"
                                         + html.escape(think[-1500:]) + "</i></blockquote>")
                        if shown:
                            if len(shown) > 2200:
                                shown = "… (continued)\n\n" + shown[-2150:]
                            parts.append(md_to_html(shown))
                        tg("sendMessageDraft", chat_id=chat_id, draft_id=draft_id,
                           text="\n\n".join(parts) or "🤔 Thinking…", parse_mode="HTML", can_stop=True)
                        last_push = time.time()
                reply = clean_reply(full)
                if not reply and not clean_reply(content_full):
                    # 200 with empty content: answer may be in reasoning only
                    reply = reasoning_as_reply(reason_full, finish_r)
                if reply:
                    record_result(api, True, 200, (time.time()-t0)*1000, tokens=tok,
                                  user_id=user_id, kind="text")
                    return finish(reply + ("\n\n⏹ Stopped" if draft_id in STOPPED else ""))
                if draft_id in STOPPED:  # stopped during thinking: do not retry
                    _discard_provider_failures(api.get("_req_id"))
                    STOPPED.discard(draft_id)
                    ACTIVE.get(user_id, set()).discard(draft_id)
                    send(chat_id, "⏹ Stopped")
                    return True
                # Empty reply (transient on some providers): retry SAME
                # model once before failing over to the next model/provider.
                record_result(api, False, 200, (time.time()-t0)*1000,
                              user_id=user_id, kind="text", detail="empty reply")
                if not api.get("_empty_retry"):
                    attempts.insert(idx, {**api, "_empty_retry": True})
                show_waiting()
        except Exception as e:
            print("stream fail", api.get("name"), scrub(e))
            record_result(api, False, 0, (time.time()-t0)*1000,
                          user_id=user_id, kind="text", detail=scrub(e))
            partial = clean_reply(full)
            if partial:  # keep what already streamed instead of re-calling every API
                try:
                    return finish(partial + "\n\n⚠️ Connection interrupted — partial reply.")
                except Exception:
                    pass
            show_waiting()
    STOPPED.discard(draft_id)
    ACTIVE.get(user_id, set()).discard(draft_id)
    if tried:
        # Overall failure: only NOW alert per-provider summaries.
        _flush_provider_failures(attempts[0].get("_req_id") if attempts else None)
        owner_alert("All providers down (stream)",
                    f"{tried} attempts tried, none replied. User {user_id}",
                    throttle_key="alldown|stream")
    return False

def ai_reply(user_id, text, hist_key=None, store=True):
    """store=False (inline/guest): no private history loaded or saved, so a
    public inline answer can never leak the user's private chat context."""
    hist_key = user_id if hist_key is None else hist_key
    hist = list(history.find({"user_id": hist_key},
                {"_id": 0, "role": 1, "content": 1}).sort("ts", 1)) if store else []
    lang = user_lang(user_id)
    msgs = [{"role": "system", "content": system_prompt(lang)}]
    msgs += [{"role": h["role"], "content": h["content"]} for h in hist]
    msgs.append({"role": "user", "content": text})
    last_err = "No API configured. Admin: /addapi name|base_url|api_key|model"
    attempts = ordered_apis("text", user_id)
    idx = 0
    while idx < len(attempts):
        api = attempts[idx]; idx += 1
        t0 = time.time()
        try:
            print("attempt", api.get("name"), api.get("model"), "sysprompt", provider_use_system_prompt(api), flush=True)
            r = SESSION.post(api["base_url"].rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {api['api_key']}"},
                json={"model": api["model"], "messages": fit_history(msgs_for_provider(msgs, lang, api), api.get("context_length"))},
                timeout=120)
            data = r.json()
            reply = extract_reply_text(data) if r.status_code == 200 else ""
            if reply and r.status_code == 200:
                record_result(api, True, 200, (time.time()-t0)*1000,
                              tokens=_usage_tokens(data), user_id=user_id, kind="text")
                if store:
                    history.insert_many([
                        {"user_id": hist_key, "role": "user", "content": text, "ts": time.time()},
                        {"user_id": hist_key, "role": "assistant", "content": reply, "ts": time.time()}])
                return reply
            err = data.get("error") if isinstance(data, dict) else None
            detail = err.get("message") if isinstance(err, dict) else err
            last_err = f"{api['name']}: HTTP {r.status_code} {detail or 'empty reply'}"[:220]
            record_result(api, False, r.status_code, (time.time()-t0)*1000,
                          user_id=user_id, kind="text", detail=scrub(detail or "empty reply"))
            if r.status_code == 200 and not reply and not api.get("_empty_retry"):
                # Empty 200 is often transient: retry same model once.
                attempts.insert(idx, {**api, "_empty_retry": True})
        except Exception as e:
            last_err = f"{api['name']}: {scrub(e)}"[:220]
            print("API fail", last_err)
            record_result(api, False, 0, (time.time()-t0)*1000,
                          user_id=user_id, kind="text", detail=scrub(e))
    print("all providers failed:", scrub(last_err))
    _flush_provider_failures(attempts[0].get("_req_id") if attempts else None)
    owner_alert("All providers down (reply)", last_err, throttle_key="alldown|reply")
    if user_id == ADMIN_ID or has_own_api(user_id):
        return "⚠️ " + last_err
    return "⚠️ Sorry, all models are busy right now — there's a lot of rush. Please try again in a minute."


# ---------- Model capabilities & category defaults ----------
CAPS = ["text", "vision", "image", "audio", "voice", "video"]
CAP_ICON = {"text": "💬 Text", "vision": "📷 Vision", "image": "🎨 Image",
            "audio": "🎧 Audio", "voice": "🔊 Voice Gen", "video": "🎬 Video"}

# Per-model purpose: what job a model is FOR. Owner assigns it in
# 🎛 Models shown to users; stored on the visible_models entry.
# Routing obeys it: an image model is NEVER tried as a chat model.
PURPOSES = ["chat", "vision", "image", "tts", "stt"]
PURPOSE_ICON = {"chat": "💬", "vision": "👁", "image": "🎨",
                "tts": "🎙", "stt": "🔊"}
PURPOSE_LABEL = {"chat": "💬 Chat", "vision": "👁 Vision",
                 "image": "🎨 Image Create/Edit", "tts": "🎙 Voice/TTS",
                 "stt": "🔊 Transcription"}
PURPOSE_DESC = {
    "chat": "text replies (photo too if the model can see)",
    "vision": "understand photos/videos + chat",
    "image": "create a new image / edit a sent photo",
    "tts": "text-to-voice replies",
    "stt": "voice-to-text transcription",
}

def detect_purpose(model):
    """Auto-detect a model's purpose from its name (owner can override)."""
    m = (model or "").lower()
    if any(k in m for k in ("whisper", "transcribe", "speech-to-text",
                            "parakeet", "canary")) or \
            re.search(r"(^|[-_/])stt($|[-_/])", m) or \
            re.search(r"(^|[-_/])asr($|[-_/])", m):
        return "stt"
    if any(k in m for k in ("tts", "text-to-speech", "eleven", "kokoro",
                            "orpheus", "playht")) or \
            re.search(r"(^|[-_/])voice($|[-_/])", m):
        return "tts"
    if any(k in m for k in ("sensenova-u", "image", "flux", "dall",
                            "imagen", "stable-diffusion", "sdxl",
                            "midjourney", "ideogram", "recraft",
                            "seedream", "kontext", "nanobanana",
                            "nano-banana")) or \
            re.search(r"(^|[-_/])u1([.\-_/]|$)", m):
        return "image"
    if any(k in m for k in ("vision", "llava", "pixtral", "minicpm-v",
                            "glm-4v", "kimi-vl", "aya-vision")) or \
            re.search(r"(^|[-_/])vl($|[-_/])", m) or "-vl" in m:
        return "vision"
    return "chat"

def purpose_allows(purpose, caps, cap):
    """May a model with this purpose serve a request of category `cap`?
    Non-chat purposes are hard-excluded from chat/vision routing."""
    caps = caps or []
    if cap == "text":
        return purpose in ("chat", "vision")
    if cap == "vision":
        return purpose == "vision" or (purpose == "chat" and "vision" in caps)
    if cap == "image":
        return purpose == "image"
    if cap == "voice":   # TTS
        return purpose == "tts" or (purpose == "chat" and "voice" in caps)
    if cap == "audio":   # STT
        return purpose == "stt" or (purpose == "chat" and "audio" in caps)
    if cap == "video":
        return purpose == "chat" and "video" in caps
    return purpose == "chat"

def detect_caps(model):
    """Guess capabilities from model name. Owner can override in panel."""
    m = (model or "").lower()
    caps = {"text"}
    if any(k in m for k in ("vision", "vl", "gpt-4o", "gpt-4.1", "gpt-5", "o1", "o3", "o4",
                            "claude", "gemini", "grok", "llama-4", "llama-3.2", "deepseek-vl",
                            "llava", "qwen2-vl", "qwen2.5-vl", "qwen3-vl", "pixtral",
                            "command-a-plus", "command-a-vision", "aya-vision",
                            "multimodal", "omni", "kimi-vl", "glm-4v", "minicpm-v",
                            "qwen4", "qwen3.8", "gemma-4", "gemma-3", "llama-4",
                            "sensenova-6")):
        caps.add("vision")
    if any(k in m for k in ("whisper", "transcribe", "stt", "speech-to-text", "asr",
                            "parakeet", "canary")):
        caps = {"audio"}
    if any(k in m for k in ("tts", "text-to-speech", "eleven", "voice", "speech",
                            "orpheus", "kokoro", "playht")):
        caps = {"voice"}
    if any(k in m for k in ("sora", "veo", "kling", "runway", "video", "wan", "hailuo")):
        caps = {"video"}
    if any(k in m for k in ("omni", "gpt-4o", "gemini")):
        caps.add("audio")
    if detect_purpose(model) == "image":
        caps = {"image"}
    return sorted(caps)

def api_caps(a):
    return [c for c in (a.get("caps") or detect_caps(a.get("model", ""))) if c in CAP_ICON]

def _stamp_attempts(attempts, req_id):
    """Stamp each attempt with request id + provider attempt total + model
    list, so record_result can alert only when a provider fully failed."""
    totals, models = {}, {}
    for a in attempts:
        totals[a["base_url"]] = totals.get(a["base_url"], 0) + 1
        models.setdefault(a["base_url"], [])
        if a["model"] not in models[a["base_url"]]:
            models[a["base_url"]].append(a["model"])
    for a in attempts:
        a["_req_id"] = req_id
        a["_prov_total"] = totals[a["base_url"]]
        a["_prov_models"] = models[a["base_url"]]
    return attempts

def _build_attempts(all_docs, visible, cap, pref=None, default_name=None,
                    rr=0, req_id=0, pref_purpose=None):
    """Attempt list, provider by provider (switching provider is LAST):
    for each provider, primary model first, then ALL its other visible
    models, each with a bounded rotating slice of its keys
    (per-provider cap ~16 attempts, total cap 40). pref=(base, model)
    puts that provider+model first; default_name's provider next/first.
    Cooled keys skipped if any fresh key exists anywhere."""
    docs = sorted(all_docs, key=lambda a: a.get("priority", 0))
    groups, order = {}, []
    for a in docs:
        if a["base_url"] not in groups:
            groups[a["base_url"]] = []
            order.append(a["base_url"])
        groups[a["base_url"]].append(a)
    vis_by_base = {}
    purpose_by = {}
    for e in visible or []:
        vis_by_base.setdefault(e["base"], [])
        if e["model"] not in vis_by_base[e["base"]]:
            vis_by_base[e["base"]].append(e["model"])
        p = e.get("purpose")
        purpose_by[(e["base"], e["model"])] = \
            p if p in PURPOSES else detect_purpose(e["model"])

    def model_caps(base, model):
        caps = set()
        for a in groups[base]:
            if a["model"] == model:
                caps.update(api_caps(a))
        return sorted(caps) if caps else detect_caps(model)

    def candidate_models(base):
        primary = []
        for a in groups[base]:
            if a["model"] not in primary:
                primary.append(a["model"])
        return primary, vis_by_base.get(base, [])

    def model_purpose(base, model):
        # pref_purpose: owner-starred default image model keeps purpose
        # "image" even when hidden from users (purpose override lives on
        # the visible entry, so hiding the model would otherwise lose it
        # and name-based detect may say "chat").
        if pref_purpose and pref and (base, model) == pref:
            return pref_purpose
        return purpose_by.get((base, model)) or detect_purpose(model)

    def model_ok(base, model):
        return purpose_allows(model_purpose(base, model),
                              model_caps(base, model), cap)

    # pref may be an owner-selected 🔒 hidden model (not primary/visible):
    # it must count as capable or image/tts/stt routing drops it entirely.
    any_capable = any(model_ok(base, m)
                      for base in order
                      for m in candidate_models(base)[0]
                      + candidate_models(base)[1]
                      + ([pref[1]] if pref and base == pref[0] else []))
    # provider order: user pref, then category default, then priority
    head = []
    if pref and pref[0] in groups:
        head.append(pref[0])
    dflt = next((a for a in docs if a["name"] == default_name), None)
    if dflt and dflt["base_url"] not in head:
        head.insert(0 if not head else 1, dflt["base_url"])
    order = head + [b for b in order if b not in head]

    now = time.time()
    any_fresh = any((a.get("cooldown_until") or 0) <= now for a in docs)
    attempts = []
    for base in order:
        gdocs = groups[base]
        primary, vis = candidate_models(base)
        if pref and base == pref[0]:
            models = [pref[1]] + [m for m in vis if m != pref[1]] \
                     + [m for m in primary if m != pref[1] and m not in vis]
        elif dflt and base == dflt["base_url"]:
            models = [dflt["model"]] + [m for m in vis if m != dflt["model"]] \
                     + [m for m in primary if m != dflt["model"] and m not in vis]
        else:
            models = primary[:1] + [m for m in vis if m not in primary[:1]] \
                     + primary[1:]
            models = list(dict.fromkeys(models))
        if any_capable:
            models = [m for m in models if model_ok(base, m)]
        elif cap in ("text", "vision"):
            # No fully-capable model: old primary fallback, but NEVER an
            # image/tts/stt model for chat or vision.
            models = [m for m in models if m in primary
                      and model_purpose(base, m) in ("chat", "vision")]
        else:
            models = []  # image/tts/stt: no purpose match = no attempt
        if not models:
            continue
        keys = [a for a in gdocs if (a.get("cooldown_until") or 0) <= now] \
            if any_fresh else list(gdocs)
        if not keys:
            continue  # whole provider cooled, fresh keys exist elsewhere
        per_model = max(1, min(len(keys), 16 // max(1, len(models))))
        offset = rr % len(keys)
        rotated = keys[offset:] + keys[:offset]
        cursor = 0
        for model in models:
            caps = model_caps(base, model)
            for i in range(per_model):
                key = rotated[(cursor + i) % len(rotated)]
                attempts.append({**key, "model": model, "caps": caps,
                                 "purpose": model_purpose(base, model),
                                 "context_length": key.get("context_length")
                                 if model == key["model"] else None})
            cursor += per_model
        if len(attempts) >= 40:
            break
    return _stamp_attempts(attempts[:40], req_id)

def ordered_apis(cap="text", user_id=None):
    """Attempts in routing order: own BYOK first; else user model pref,
    then category-default provider, then providers by priority. Within a
    provider ALL its models (primary + visible) are tried before moving
    to the next provider."""
    global _rr, _rr_own, _req_counter
    _req_counter += 1
    req_id = _req_counter
    default = cfg(f"default_{cap}")
    if user_id:
        own_all = list(user_apis.find({"user_id": user_id, "enabled": True}))
        own = [a for a in own_all
               if purpose_allows(detect_purpose(a["model"]),
                                 api_caps(a), cap)]
        if not own and cap in ("text", "vision"):
            # BYOK chat model fallback (old behaviour), never image/tts/stt
            own = [a for a in own_all
                   if detect_purpose(a["model"]) in ("chat", "vision")]
        if own:
            if len(own) > 1:  # rotate user's own keys like owner keys
                _rr_own = (_rr_own + 1) % len(own)
                own = own[_rr_own:] + own[:_rr_own]
            # user's own API first, no owner quota used
            return _stamp_attempts(
                [dict(a, purpose=detect_purpose(a["model"]))
                 for a in _drop_cooled(own)][:40], req_id)
    all_docs = list(apis.find({"enabled": True}).sort("priority", 1))
    if not all_docs:
        return []
    def _doc_base(base):
        """Stored base -> exact enabled-provider base_url (slash-tolerant),
        or None when that provider is OFF/deleted."""
        b = (base or "").rstrip("/")
        return next((a["base_url"] for a in all_docs
                     if a["base_url"].rstrip("/") == b), None)
    pref, pref_purpose = None, None
    if cap == "image":
        # Owner-starred default image model (base|model in config) is
        # tried FIRST for /create + edit, regardless of the user's model
        # selection and regardless of whether the model is shown to
        # users. Only requirement: its provider is ON. (Previously this
        # required a visible_models entry with purpose=image, so hiding
        # the model silently broke /create with "No image model…".)
        raw_def = cfg("default_image_model") or ""
        if "|" in raw_def:
            dbase, dmodel = raw_def.rsplit("|", 1)
            real_base = _doc_base(dbase)
            if real_base and dmodel:
                pref, pref_purpose = (real_base, dmodel), "image"
    if user_id and not pref:
        raw = (users.find_one({"user_id": user_id}, {"model_pref": 1})
               or {}).get("model_pref")
        if raw and "|" in raw:
            pbase, pmodel = raw.rsplit("|", 1)
            pbase = _doc_base(pbase) or pbase
            # hidden/disabled/deleted pref silently = auto, EXCEPT the
            # owner may select any model of an ON provider (🔒 hidden
            # included); all_docs only holds enabled providers.
            entry = next((e for e in visible_models()
                          if e["base"].rstrip("/") == pbase.rstrip("/")
                          and e["model"] == pmodel), None)
            purpose = None
            if entry:
                purpose = entry.get("purpose") or detect_purpose(pmodel)
            elif user_id == ADMIN_ID and _doc_base(pbase):
                purpose = detect_purpose(pmodel)
            if purpose and purpose_allows(purpose, detect_caps(pmodel), cap):
                pref = (pbase, pmodel)
    _rr += 1
    return _build_attempts(all_docs, visible_models(), cap, pref=pref,
                           default_name=default, rr=_rr, req_id=req_id,
                           pref_purpose=pref_purpose)

def split_thinking(text):
    """Return (thinking, main). Thinking shown live in quote, never stored."""
    t = text or ""
    think = ""
    for tag in ("think", "thinking", "reasoning"):
        m = re.search(rf"<{tag}>(.*?)(?:</{tag}>|$)", t, flags=re.S | re.I)
        if m:
            think = m.group(1).strip()
            t = re.sub(rf"<{tag}>.*?(?:</{tag}>|$)", "", t, flags=re.S | re.I)
            break
    if not think and t.lstrip().lower().startswith(("thinking:", "reasoning:")):
        parts = re.split(r"\n\n", t, maxsplit=1)
        if len(parts) == 2:
            think = re.sub(r"^\s*(Thinking|Reasoning):\s*", "", parts[0], flags=re.I).strip()
            t = parts[1]
        else:
            think = re.sub(r"^\s*(Thinking|Reasoning):\s*", "", t, flags=re.I).strip()
            t = ""
    return think, t.strip()

def clean_reply(text):
    """Strip thinking blocks, artifact tags and whole-reply fence wrappers
    from model output. Code-block contents are never touched."""
    if not text:
        return text
    t = text.strip()
    for tag in ("think", "thinking", "reasoning"):
        t = re.sub(rf"<{tag}>.*?</{tag}>", "", t, flags=re.S | re.I)
    # Normalize ''' / ~~~ fences to ``` so renderer + file extraction work.
    t = re.sub(r"(?:'''|~~~)[ \t]*([\w+-]*)[^\n]*\n(.*?)\n?(?:'''|~~~)",
               lambda m: f"```{m.group(1)}\n{m.group(2)}\n```", t, flags=re.S)
    # Whole reply wrapped in one fence: unwrap prose wrappers, keep real code.
    m = re.fullmatch(r"```[ \t]*([\w+-]*)[ \t]*\n(.*)\n?```", t, flags=re.S)
    if m and t.count("```") == 2 and m.group(1).lower() in \
            ("", "markdown", "md", "text", "txt", "plain"):
        t = m.group(2).strip()
    t = _strip_stray_tags(t)
    if t.lstrip().lower().startswith(("thinking:", "reasoning:")):
        t = re.sub(r"^\s*(Thinking|Reasoning):.*?\n\n", "", t,
                   flags=re.S | re.I, count=1)
    if len(re.findall(r"^```", t, flags=re.M)) % 2:  # unclosed fence
        t += "\n```"
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

# ---------- Owner-only API management (any OpenAI-compatible provider) ----------

def normalize_base(url):
    url = url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/models"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url

def mask_key(key):
    return "••••" + key[-4:] if len(key) > 4 else "••••"

def model_context(base_url, api_key, model):
    """Real context limit from provider /models metadata, if given."""
    try:
        r = SESSION.get(base_url.rstrip("/") + "/models",
                         headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
        for m in r.json().get("data", []):
            if m.get("id") == model:
                for k in ("context_length", "max_model_len", "context_window",
                          "max_context_length", "input_token_limit"):
                    v = m.get(k) or (m.get("top_provider") or {}).get(k)
                    if isinstance(v, int) and v > 0:
                        return v
    except Exception:
        pass
    return None

def fit_history(msgs, ctx):
    """No artificial limit: send full history; only trim oldest if it
    exceeds the model's real context window (leave room for reply)."""
    if not ctx:
        return msgs
    budget = int(ctx * 0.85) * 4  # chars approx, reserve 15% for reply
    total = sum(len(m["content"]) for m in msgs if isinstance(m["content"], str))
    while total > budget and len(msgs) > 2:
        removed = msgs.pop(1)  # oldest after system prompt
        total -= len(removed["content"]) if isinstance(removed["content"], str) else 0
    return msgs

def fetch_models(base_url, api_key):
    """GET {base}/models -> (model_id list, error string)."""
    try:
        r = SESSION.get(base_url.rstrip("/") + "/models",
                         headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
        data = r.json()
        items = data.get("data") or data.get("models") or []
        models = []
        for it in items:
            mid = it.get("id") or it.get("name") if isinstance(it, dict) else str(it)
            if mid:
                mid = mid[7:] if mid.startswith("models/") else mid
            if mid and mid not in models:
                models.append(mid)
        if models:
            return sorted(models), ""
        err = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else data.get("error")
        return [], f"HTTP {r.status_code}: {err or 'no models in response'}"
    except Exception as e:
        return [], str(e)[:200]

def test_api(base_url, api_key, model):
    """Real chat test -> (ok, detail)."""
    try:
        r = SESSION.post(base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model,
                  "messages": [{"role": "user", "content": "Reply with exactly: OK"}]},
            timeout=90)
        data = r.json()
        content, reason = extract_delta(data)
        reply = clean_reply(content)
        if reply or reason:
            return True, (reply or reason)[:120]
        err = data.get("error") if isinstance(data, dict) else None
        detail = err.get("message") if isinstance(err, dict) else err
        return False, f"HTTP {r.status_code}: {detail or 'empty reply'}"[:220]
    except Exception as e:
        try:
            err = data.get("error", {})
            detail = err.get("message") if isinstance(err, dict) else str(err)
            return False, f"HTTP {r.status_code}: {detail or str(e)[:160]}"
        except Exception:
            return False, str(e)[:200]

def set_state(user_id, **kw):
    kw["updated_at"] = time.time()  # lets cleanup age out stale flows
    admin_state.update_one({"_id": user_id}, {"$set": kw}, upsert=True)

def get_state(user_id):
    return admin_state.find_one({"_id": user_id}) or {}

def clear_state(user_id):
    admin_state.delete_one({"_id": user_id})

def admin_panel_markup():
    return {"inline_keyboard": [
        [{"text": "➕ Add API Provider", "callback_data": "adm:add", "style": "success"}],
        [{"text": "📋 My APIs", "callback_data": "adm:list", "style": "primary"},
         {"text": "📊 Stats", "callback_data": "adm:stats", "style": "primary"}],
        [{"text": "📝 System Prompt", "callback_data": "adm:sysprompt", "style": "primary"},
         {"text": "🎨 Image Settings", "callback_data": "adm:imgsys", "style": "primary"}],
        [{"text": "🧹 Clear All Chats", "callback_data": "adm:clearall", "style": "danger"}],
        [{"text": "👥 Users", "callback_data": "adm:users", "style": "primary"},
         {"text": "🔧 Maintenance", "callback_data": "adm:maint", "style": "danger"}],
        [{"text": "🎁 Free Limit", "callback_data": "adm:freelimit", "style": "success"},
         {"text": "📢 Channel", "callback_data": "adm:channel", "style": "primary"}],
        [{"text": "📢 Broadcast", "callback_data": "adm:bc", "style": "success"}],
        [{"text": "🛡️ Anti-spam " + ("ON" if antispam_on() else "OFF"),
          "callback_data": "adm:antispam",
          "style": "success" if antispam_on() else "danger"}],
    ]}

def send_admin_panel(chat_id, message_id=None):
    n = apis.count_documents({})
    on = apis.count_documents({"enabled": True})
    edit_or_send(chat_id,
         f"👑 Owner Panel\n\nAPIs: {n} total, {on} enabled\n"
         "Add unlimited providers (Cohere, OpenAI, OpenRouter, SenseNova, Inferway, "
         "any OpenAI-compatible API). Bot tries them in priority order as fallback.",
         reply_markup=admin_panel_markup(), message_id=message_id)

def provider_name(doc_name):
    """cohere / Cohere-01 -> Cohere (strip trailing -NN key suffix)."""
    return re.sub(r"-\d+$", "", doc_name).title()

def group_apis(docs):
    """Group key docs into providers by (base_url, model), priority order."""
    groups = {}
    for a in sorted(docs, key=lambda x: x.get("priority", 0)):
        groups.setdefault((a["base_url"], a["model"]), []).append(a)
    return list(groups.values())

def provider_groups():
    return group_apis(list(apis.find().sort("priority", 1)))

def prov_key(a):
    """Stable provider identity for visibility/model_pref: base_url|model."""
    return f"{a['base_url']}|{a['model']}"

def visible_providers():
    v = cfg("visible_providers", []) or []
    return list(v) if isinstance(v, list) else []

def visible_models():
    """Models shown in user switcher: [{base, model, display, purpose}].
    Purpose defaults to auto-detect for old entries (backward compatible).
    Migrates legacy visible_providers ("base|model") on read."""
    v = cfg("visible_models", None)
    if isinstance(v, list) and v:
        out = []
        for e in v:
            if isinstance(e, dict) and e.get("base") and e.get("model"):
                p = e.get("purpose")
                out.append({"base": e["base"], "model": e["model"],
                            "display": e.get("display") or e["model"],
                            "purpose": p if p in PURPOSES
                            else detect_purpose(e["model"])})
        if out:
            return out
    out = []
    for key in visible_providers():
        if "|" in key:
            base, model = key.rsplit("|", 1)
            out.append({"base": base, "model": model, "display": model,
                        "purpose": detect_purpose(model)})
    return out

def save_visible_models(entries):
    """Dedupe + persist; keep legacy visible_providers in sync."""
    seen, out = set(), []
    for e in entries:
        k = (e["base"], e["model"])
        if k not in seen:
            seen.add(k)
            p = e.get("purpose")
            out.append({"base": e["base"], "model": e["model"],
                        "display": e.get("display") or e["model"],
                        "purpose": p if p in PURPOSES
                        else detect_purpose(e["model"])})
    set_cfg("visible_models", out)
    set_cfg("visible_providers", [f"{e['base']}|{e['model']}" for e in out])
    return out

def visible_model_entries():
    """Visible models whose provider has enabled keys, + provider name."""
    out = []
    for e in visible_models():
        docs = list(apis.find({"base_url": e["base"], "enabled": True})
                    .sort("priority", 1))
        if docs:
            out.append({**e, "provider": provider_name(docs[0]["name"])})
    return out

# Owner sees ALL models of ON providers in the switcher (hidden = 🔒).
# Fetched /models lists are cached in config (6h) so the switcher does
# not hit every provider on every open; primary + shown models are
# always included even if a fetch fails.
PROVIDER_MODELS_TTL = 6 * 3600
_switcher_mem = {}  # user_id -> (entries, ts); callback index stability

def _save_provider_models(base, models):
    if not models:
        return
    cache = cfg("provider_models_cache", {}) or {}
    if not isinstance(cache, dict):
        cache = {}
    cache[base] = {"models": list(models), "ts": time.time()}
    set_cfg("provider_models_cache", cache)

def provider_all_models(base, docs):
    """Every known model of one provider: primary doc models + shown
    models + cached/fetched /models list (refreshed when stale)."""
    cache = cfg("provider_models_cache", {}) or {}
    hit = cache.get(base) if isinstance(cache, dict) else None
    models = []
    if isinstance(hit, dict):
        models = list(hit.get("models") or [])
        stale = time.time() - (hit.get("ts") or 0) > PROVIDER_MODELS_TTL
    else:
        stale = True
    if stale and docs:
        fetched, _err = fetch_models(base, docs[0]["api_key"])
        if fetched:
            models = fetched
            _save_provider_models(base, fetched)
    out = []
    for m in [a["model"] for a in docs] + \
            [e["model"] for e in visible_models() if e["base"] == base] + models:
        if m and m not in out:
            out.append(m)
    return out

def owner_model_entries():
    """ALL models of every ON (enabled-key) provider, shown first per
    provider; hidden ones flagged hidden=True (🔒 owner-only)."""
    docs = list(apis.find({"enabled": True}).sort("priority", 1))
    groups, order = {}, []
    for a in docs:
        if a["base_url"] not in groups:
            groups[a["base_url"]] = []
            order.append(a["base_url"])
        groups[a["base_url"]].append(a)
    shown = {(e["base"], e["model"]): e for e in visible_models()}
    out = []
    for base in order:
        gdocs = groups[base]
        provider = provider_name(gdocs[0]["name"])
        models = provider_all_models(base, gdocs)
        shown_models = [e["model"] for e in visible_models()
                        if e["base"] == base and e["model"] in models]
        ordered = shown_models + [m for m in models if m not in shown_models]
        for m in ordered:
            e = shown.get((base, m))
            out.append({"base": base, "model": m,
                        "display": e["display"] if e else m,
                        "purpose": e["purpose"] if e else detect_purpose(m),
                        "provider": provider, "hidden": e is None})
    return out

def switcher_entries(user_id):
    """Models this user may pick: owner = all (🔒 hidden included),
    regular users = only models shown to users."""
    if user_id == ADMIN_ID:
        entries = owner_model_entries()
    else:
        entries = [{**e, "hidden": False}
                   for e in visible_model_entries()]
    _switcher_mem[user_id] = (entries, time.time())
    return entries

def cached_switcher_entries(user_id):
    """Entries as rendered (index-stable for callbacks), else rebuild."""
    hit = _switcher_mem.get(user_id)
    if hit and time.time() - hit[1] < 600:
        return hit[0]
    return switcher_entries(user_id)

def toggle_visible_model(base, model):
    entries = visible_models()
    if any(e["base"] == base and e["model"] == model for e in entries):
        entries = [e for e in entries
                   if not (e["base"] == base and e["model"] == model)]
    else:
        entries.append({"base": base, "model": model, "display": model,
                        "purpose": detect_purpose(model)})
    return save_visible_models(entries)

def group_of(name):
    """All key docs of the provider that doc `name` belongs to ([] if gone)."""
    a = apis.find_one({"name": name})
    if not a:
        return []
    return list(apis.find({"base_url": a["base_url"], "model": a["model"]}).sort("priority", 1))

def send_api_list(chat_id, message_id=None):
    rows = []
    for g in provider_groups():
        first = g[0]
        on = sum(1 for a in g if a["enabled"])
        icon = "🟢" if on else "🔴"
        rows.append([{"text": f"{icon} {provider_name(first['name'])} — {first['model']} • {on}/{len(g)} keys"[:52],
                      "callback_data": f"adm:prov:{first['name']}"},
                     {"text": "🔴 OFF" if on else "🟢 ON",
                      "callback_data": f"adm:provtoggle:{first['name']}",
                      "style": "danger" if on else "success"}])
    rows.append([{"text": "➕ Add API Provider", "callback_data": "adm:add", "style": "success"}])
    rows.append([{"text": "⬅️ Owner Panel", "callback_data": "adm:panel"}])
    edit_or_send(chat_id, "📋 My API Providers (tap one to manage its keys)" if len(rows) > 2 else "📋 No APIs yet.",
         reply_markup={"inline_keyboard": rows}, message_id=message_id)

def send_provider_detail(chat_id, name, message_id=None):
    g = group_of(name)
    if not g:
        return edit_or_send(chat_id, "❌ Provider not found.", message_id=message_id)
    first = g[0]
    caps = api_caps(first)
    names = {a["name"] for a in g}
    defaults = [CAP_ICON[c] for c in CAPS if cfg(f"default_{c}") in names]
    on = sum(1 for a in g if a["enabled"])
    shown = [e for e in visible_models() if e["base"] == first["base_url"]]
    vis = any(e["model"] == first["model"] for e in shown)
    cap_btns = [[{"text": f"{'✅' if c in caps else '⬜'} {CAP_ICON[c]}",
                  "callback_data": f"adm:cap:{first['name']}:{c}"} for c in CAPS[i:i+3]]
                for i in (0, 3)]
    def_btns = [[{"text": f"⭐ {CAP_ICON[c]}", "callback_data": f"adm:def:{first['name']}:{c}"}
                 for c in CAPS[i:i+3]] for i in (0, 3)]
    key_rows = [[{"text": f"{'🟢' if a['enabled'] else '🔴'} Key {i} {mask_key(a['api_key'])}",
                  "callback_data": f"adm:keytoggle:{a['name']}"},
                 {"text": "🗑", "callback_data": f"adm:keydel:{a['name']}"}]
                for i, a in enumerate(g, 1)]
    edit_or_send(chat_id,
         f"🔌 {provider_name(first['name'])}\n"
         f"Model: {first['model']}\n"
         f"Base URL: {first['base_url']}\n"
         f"Keys: {on}/{len(g)} enabled (bot rotates them automatically)\n"
         f"Priority: {first['priority']}\n"
         f"🧩 Capabilities: {', '.join(CAP_ICON[c] for c in caps)}\n"
         f"⭐ Default for: {', '.join(defaults) if defaults else '—'}\n"
         f"👁 Main model in switcher: {'✅ Yes' if vis else '❌ No'}\n"
         f"🎛 Models shown to users: {len(shown)}\n"
         f"🧠 System Prompt: {'✅ ON' if provider_use_system_prompt(first) else '❌ OFF'}"
         f"{'' if provider_use_system_prompt(first) else ' (owner prompt not sent to this provider)'}\n\n"
         "Tap a key to enable/disable it. 🗑 deletes that key.\n"
         "Tap capability to toggle (whole provider). ⭐ row = default for that category.",
         reply_markup={"inline_keyboard": [
             *key_rows,
             [{"text": "➕ Add Key", "callback_data": f"adm:addkey:{first['name']}", "style": "success"}],
             [{"text": "👁 Hide main model" if vis else "👁 Show main model",
               "callback_data": f"adm:vis:{first['name']}"},
              {"text": "🎛 Models shown to users",
               "callback_data": f"adm:vmodels:{first['name']}", "style": "primary"}],
             [{"text": "🧪 Test", "callback_data": f"adm:test:{first['name']}"},
              {"text": "🤖 Change Model", "callback_data": f"adm:models:{first['name']}"}],
             [{"text": "⬆️ Priority Up", "callback_data": f"adm:up:{first['name']}"},
              {"text": "⬇️ Priority Down", "callback_data": f"adm:down:{first['name']}"}],
             [{"text": "🔴 Disable All" if on else "🟢 Enable All",
               "callback_data": f"adm:toggle:{first['name']}"},
              {"text": "🗑 Delete Provider", "callback_data": f"adm:del:{first['name']}"}],
             [{"text": f"🧠 System Prompt: {'✅ ON' if provider_use_system_prompt(first) else '❌ OFF'}",
               "callback_data": f"adm:sysptoggle:{first['name']}"}],
             *cap_btns, *def_btns,
             [{"text": "⬅️ My APIs", "callback_data": "adm:list"}],
         ]}, message_id=message_id)

MODELS_PER_PAGE = 8

def send_visible_models_screen(chat_id, user_id, prov_name, page=0,
                               message_id=None, refetch=False):
    """Owner: choose which of this provider's models users see + display names."""
    g = group_of(prov_name)
    if not g:
        return edit_or_send(chat_id, "❌ Provider not found.", message_id=message_id)
    first = g[0]
    st = get_state(user_id)
    models = st.get("vm_models") if st.get("vm_base") == first["base_url"] else None
    if refetch or not models:
        a = next((x for x in g if x["enabled"]), first)
        edit_or_send(chat_id, f"🔍 Fetching models from {provider_name(prov_name)}…",
                     message_id=message_id)
        fetched, err = fetch_models(a["base_url"], a["api_key"])
        if fetched:
            _save_provider_models(first["base_url"], fetched)
        models = list(fetched)
        for m in [first["model"]] + [e["model"] for e in visible_models()
                                     if e["base"] == first["base_url"]]:
            if m not in models:
                models.append(m)
        if err and not fetched:
            models = models or [first["model"]]
    set_state(user_id, step="visible_models", vm_prov=first["name"],
              vm_base=first["base_url"], vm_models=models, vm_page=page)
    shown = {e["model"]: e for e in visible_models()
             if e["base"] == first["base_url"]}
    default_img = cfg("default_image_model") or ""
    pages = max(1, (len(models) + MODELS_PER_PAGE - 1) // MODELS_PER_PAGE)
    page = min(max(page, 0), pages - 1)
    rows = []
    for i, m in enumerate(models[page * MODELS_PER_PAGE:(page + 1) * MODELS_PER_PAGE],
                          start=page * MODELS_PER_PAGE):
        on = m in shown
        purpose = shown[m]["purpose"] if on else detect_purpose(m)
        label = shown[m]["display"] if on else m
        if on and shown[m]["display"] != m:
            label = f"{shown[m]['display']} ({m})"
        star = "⭐" if default_img == f"{first['base_url']}|{m}" else ""
        row = [{"text": f"{'✅' if on else '⬜'} {PURPOSE_ICON[purpose]}{star} {label}"[:44],
                "callback_data": f"adm:mv:{i}"}]
        if on:
            row.append({"text": f"{PURPOSE_ICON[purpose]} Purpose",
                        "callback_data": f"adm:mpurp:{i}"})
            row.append({"text": "✏️", "callback_data": f"adm:mr:{i}"})
        rows.append(row)
    nav = []
    if page > 0:
        nav.append({"text": "⬅️ Prev", "callback_data": f"adm:mpage:{page - 1}"})
    if page < pages - 1:
        nav.append({"text": "Next ➡️", "callback_data": f"adm:mpage:{page + 1}"})
    if nav:
        rows.append(nav)
    rows.append([{"text": "✍️ Add model manually", "callback_data": "adm:vmadd"},
                 {"text": "🔄 Refresh list", "callback_data": "adm:vmrefresh"}])
    rows.append([{"text": "⬅️ Back to provider",
                  "callback_data": f"adm:prov:{first['name']}"}])
    edit_or_send(chat_id,
        f"🎛 {provider_name(prov_name)} — models shown to users\n\n"
        f"{len(shown)} shown • {len(models)} models • page {page + 1}/{pages}\n"
        "Tap ✅/⬜ to show/hide. Purpose = what this model is FOR "
        "(💬 chat · 👁 vision · 🎨 image · 🎙 voice · 🔊 transcription) — "
        "routing obeys it. ✏️ sets the name users see.",
        reply_markup={"inline_keyboard": rows}, message_id=message_id)

def send_purpose_screen(chat_id, user_id, idx, message_id=None):
    """Owner: assign what job one shown model is for (+ ⭐ image default)."""
    st = get_state(user_id)
    models = st.get("vm_models") or []
    base = st.get("vm_base")
    if not (0 <= idx < len(models)) or not base:
        return edit_or_send(chat_id, "❌ Session expired. Open the provider again.",
                            message_id=message_id)
    model = models[idx]
    entry = next((e for e in visible_models()
                  if e["base"] == base and e["model"] == model), None)
    if not entry:
        return edit_or_send(chat_id, "❌ Show this model to users first (✅), "
                                     "then set its purpose.",
                            message_id=message_id)
    cur = entry["purpose"]
    is_def = (cfg("default_image_model") or "") == f"{base}|{model}"
    rows = [[{"text": f"{'✅' if cur == p else '⬜'} {PURPOSE_LABEL[p]}",
              "callback_data": f"adm:mpset:{idx}:{p}"}] for p in PURPOSES]
    if cur == "image":
        rows.append([{"text": "⭐ Default image model ✅" if is_def
                      else "⭐ Make default image model",
                      "callback_data": f"adm:mpdef:{idx}",
                      "style": "success"}])
    rows.append([{"text": "⬅️ Back to models",
                  "callback_data": f"adm:mpage:{st.get('vm_page', 0)}"}])
    edit_or_send(chat_id,
        f"🎯 Purpose — {entry['display']}\n"
        f"Real model: {model}\n\n"
        "Choose what this model is FOR. Bot routing obeys it:\n"
        + "\n".join(f"{PURPOSE_LABEL[p]} — {PURPOSE_DESC[p]}"
                     for p in PURPOSES)
        + ("\n\n⭐ Default image model is used for photo 'edit:' "
           "requests when the user has not picked an image model."
           if cur == "image" else ""),
        reply_markup={"inline_keyboard": rows}, message_id=message_id)

def send_api_detail(chat_id, name, message_id=None):
    # old flat-list buttons land on the provider page now
    send_provider_detail(chat_id, name, message_id=message_id)


def send_model_picker(chat_id, user_id, page=0, message_id=None):
    st = get_state(user_id)
    models = st.get("models", [])
    pages = max(1, (len(models) + MODELS_PER_PAGE - 1) // MODELS_PER_PAGE)
    page = min(max(page, 0), pages - 1)
    set_state(user_id, page=page)
    rows = [[{"text": m[:55], "callback_data": f"adm:model:{i}"}]
            for i, m in enumerate(models[page * MODELS_PER_PAGE:(page + 1) * MODELS_PER_PAGE],
                                  start=page * MODELS_PER_PAGE)]
    nav = []
    if page > 0:
        nav.append({"text": "⬅️ Prev", "callback_data": f"adm:page:{page - 1}"})
    if page < pages - 1:
        nav.append({"text": "Next ➡️", "callback_data": f"adm:page:{page + 1}"})
    if nav:
        rows.append(nav)
    rows.append([{"text": "✍️ Type model name manually", "callback_data": "adm:manualmodel"}])
    rows.append([{"text": "❌ Cancel", "callback_data": "adm:cancel"}])
    edit_or_send(chat_id,
         f"🤖 Select model for '{st.get('name')}'\n{len(models)} models fetched • page {page + 1}/{pages}\n"
         "Selected model will be test-called before saving.",
         reply_markup={"inline_keyboard": rows}, message_id=message_id)

def finish_model_choice(chat_id, user_id, model, message_id=None):
    """Test the chosen model, then save (add flow) or update (change flow)."""
    st = get_state(user_id)
    if not st:
        return edit_or_send(chat_id, "❌ Session expired. Start again from /admin", message_id=message_id)
    edit_or_send(chat_id, f"🧪 Testing '{model}' on {st['name']}…", message_id=message_id)
    ok, detail = test_api(st["base_url"], st["api_key"], model)
    if not ok:
        return edit_or_send(chat_id,
                    f"❌ Test failed for '{model}':\n{detail}\n\nPick another model or cancel.",
                    reply_markup={"inline_keyboard": [
                        [{"text": "🤖 Select another model", "callback_data": "adm:page:0"}],
                        [{"text": "✍️ Type model name manually", "callback_data": "adm:manualmodel"}],
                        [{"text": "❌ Cancel", "callback_data": "adm:cancel"}],
                    ]})
    if st.get("mode") == "change":
        apis.update_many({"base_url": st["base_url"], "model": st.get("old_model")},
            {"$set": {"model": model, "caps": detect_caps(model),
             "context_length": model_context(st["base_url"], st["api_key"], model)}})
        entries = visible_models()
        for e in entries:  # keep shown under new model, keep custom display
            if e["base"] == st["base_url"] and e["model"] == st.get("old_model"):
                if e["display"] == e["model"]:
                    e["display"] = model
                if e.get("purpose") == detect_purpose(e["model"]):
                    e["purpose"] = detect_purpose(model)
                e["model"] = model
        save_visible_models(entries)
        clear_state(user_id)
        return send_provider_detail(chat_id, st.get("prov") or st["name"], message_id=message_id)
    last = apis.find_one(sort=[("priority", -1)])
    prio = (last["priority"] + 1) if last else 1
    apis.insert_one({"name": st["name"], "base_url": st["base_url"],
                     "api_key": st["api_key"], "model": model, "caps": detect_caps(model),
                  "context_length": model_context(st["base_url"], st["api_key"], model),
                     "priority": prio, "enabled": True})
    clear_state(user_id)
    send_api_list(chat_id, message_id=message_id)

def send_sysprompt(chat_id, message_id=None):
    cur = get_system_prompt()
    preview = cur if len(cur) <= 1500 else cur[:1500] + f"\n… ({len(cur)} chars total)"
    edit_or_send(chat_id, f"📝 System Prompt\n\n{preview}",
        reply_markup={"inline_keyboard": [
            [{"text": "✏️ Change Prompt", "callback_data": "adm:syschange"}],
            [{"text": "♻️ Reset Default", "callback_data": "adm:sysreset"}],
            [{"text": "⬅️ Owner Panel", "callback_data": "adm:panel"}]]},
        message_id=message_id)


# ---------- 🎨 Choose default image model (provider -> model / auto) ----------
def _img_providers():
    """Providers grouped by base_url, ON (enabled keys) first."""
    groups, order = {}, []
    for a in apis.find().sort("priority", 1):
        base = a["base_url"]
        if base not in groups:
            groups[base] = []
            order.append(base)
        groups[base].append(a)
    out = []
    for base in order:
        docs = groups[base]
        out.append({"base": base, "docs": docs,
                    "name": provider_name(docs[0]["name"]),
                    "on": sum(1 for d in docs if d.get("enabled")),
                    "total": len(docs)})
    out.sort(key=lambda g: 0 if g["on"] else 1)  # stable: ON first
    return out

def _default_image_label():
    """'Provider / model' of starred default, or '(not set)'."""
    raw = cfg("default_image_model") or ""
    if "|" not in raw:
        return "(not set)"
    base, model = raw.rsplit("|", 1)
    doc = apis.find_one({"base_url": base}) or \
        apis.find_one({"base_url": base.rstrip("/")}) or \
        apis.find_one({"base_url": base.rstrip("/") + "/"})
    prov = provider_name(doc["name"]) if doc else base
    return f"{prov} / {model}"

def set_default_image_model(base, model):
    """Star base|model as default image model + purpose=image entry.
    Works for models hidden from users (entry created if missing)."""
    entries = visible_models()
    entry = next((e for e in entries
                  if e["base"] == base and e["model"] == model), None)
    if entry:
        entry["purpose"] = "image"
    else:
        entries.append({"base": base, "model": model, "display": model,
                        "purpose": "image"})
    save_visible_models(entries)
    set_cfg("default_image_model", f"{base}|{model}")
    doc = apis.find_one({"base_url": base, "enabled": True}) or \
        apis.find_one({"base_url": base})
    if doc:
        set_cfg("default_image", doc["name"])
    return doc

# Known-good image models, best first (auto-choose ranking).
_IMAGE_MODEL_RANK = ["sensenova-u1.6-lite", "sensenova-u1", "gpt-image",
                     "nano-banana", "nanobanana", "flux", "seedream",
                     "imagen", "dall", "ideogram", "recraft", "kontext",
                     "qwen-image", "stable-diffusion", "sdxl", "image"]

def pick_best_image_model(candidates):
    """candidates: [{base, provider, model, purpose}] -> best or None.
    Only image-purpose / known image models qualify."""
    best, best_score = None, None
    for i, c in enumerate(candidates):
        m = (c.get("model") or "").lower()
        rank = next((r for r, k in enumerate(_IMAGE_MODEL_RANK)
                     if k in m), None)
        if c.get("purpose") != "image" and rank is None:
            continue
        score = (rank if rank is not None else len(_IMAGE_MODEL_RANK), i)
        if best_score is None or score < best_score:
            best, best_score = c, score
    return best

def auto_choose_image_model():
    """Scan ON providers' models, star the best image model.
    Returns picked {base, provider, model} or None."""
    candidates = []
    shown = {(e["base"], e["model"]): e for e in visible_models()}
    for g in _img_providers():
        if not g["on"]:
            continue
        docs = [d for d in g["docs"] if d.get("enabled")] or g["docs"]
        for m in provider_all_models(g["base"], docs):
            e = shown.get((g["base"], m))
            candidates.append({
                "base": g["base"], "provider": g["name"], "model": m,
                "purpose": e["purpose"] if e else detect_purpose(m)})
    best = pick_best_image_model(candidates)
    if best:
        set_default_image_model(best["base"], best["model"])
    return best

def send_img_choose_provider(chat_id, user_id, message_id=None):
    provs = _img_providers()
    set_state(user_id, step="imgchoose",
              img_bases=[g["base"] for g in provs])
    if not provs:
        return edit_or_send(chat_id, "❌ No API providers yet. Add one first.",
            reply_markup={"inline_keyboard": [[
                {"text": "⬅️ Image Settings", "callback_data": "adm:imgsys"}]]},
            message_id=message_id)
    rows = []
    for i, g in enumerate(provs):
        icon = "🟢 ON" if g["on"] else "🔴 OFF"
        rows.append([{"text": f"{icon} {g['name']} • {g['on']}/{g['total']} keys"[:52],
                      "callback_data": f"adm:imgprov:{i}"}])
    rows.append([{"text": "🤖 Auto-choose best", "callback_data": "adm:imgauto",
                  "style": "success"}])
    rows.append([{"text": "⬅️ Image Settings", "callback_data": "adm:imgsys"}])
    edit_or_send(chat_id,
        "🎨 Choose Image Model\n\n"
        f"⭐ Current: {_default_image_label()}\n\n"
        "Pick a provider:",
        reply_markup={"inline_keyboard": rows}, message_id=message_id)

def send_img_choose_models(chat_id, user_id, idx, page=0, message_id=None):
    st = get_state(user_id)
    bases = st.get("img_bases") or []
    if idx is not None:
        if not (0 <= idx < len(bases)):
            return edit_or_send(chat_id,
                "❌ Session expired. Open Image Settings again.",
                message_id=message_id)
        base = bases[idx]
        docs = list(apis.find({"base_url": base}).sort("priority", 1))
        if not docs:
            return edit_or_send(chat_id, "❌ Provider not found.",
                                message_id=message_id)
        edit_or_send(chat_id, f"🔍 Fetching models from {provider_name(docs[0]['name'])}…",
                     message_id=message_id)
        models = provider_all_models(base, docs)
        set_state(user_id, step="imgchoose", img_base=base,
                  img_models=models, img_page=page)
    else:
        base = st.get("img_base")
        models = st.get("img_models") or []
        if not base or not models:
            return edit_or_send(chat_id,
                "❌ Session expired. Open Image Settings again.",
                message_id=message_id)
        docs = list(apis.find({"base_url": base}).sort("priority", 1))
    shown = {e["model"]: e for e in visible_models() if e["base"] == base}
    default_img = cfg("default_image_model") or ""
    pages = max(1, (len(models) + MODELS_PER_PAGE - 1) // MODELS_PER_PAGE)
    page = min(max(page, 0), pages - 1)
    set_state(user_id, img_page=page)
    rows = []
    for i, m in enumerate(models[page * MODELS_PER_PAGE:(page + 1) * MODELS_PER_PAGE],
                          start=page * MODELS_PER_PAGE):
        e = shown.get(m)
        purpose = e["purpose"] if e else detect_purpose(m)
        label = e["display"] if e else m
        if e and e["display"] != m:
            label = f"{e['display']} ({m})"
        star = "⭐ " if default_img == f"{base}|{m}" else ""
        lock = "" if e else "🔒 "
        rows.append([{"text": f"{star}{lock}{PURPOSE_ICON[purpose]} {label}"[:52],
                      "callback_data": f"adm:imgmodel:{i}"}])
    nav = []
    if page > 0:
        nav.append({"text": "⬅️ Prev", "callback_data": f"adm:imgmpage:{page - 1}"})
    if page < pages - 1:
        nav.append({"text": "Next ➡️", "callback_data": f"adm:imgmpage:{page + 1}"})
    if nav:
        rows.append(nav)
    rows.append([{"text": "⬅️ Providers", "callback_data": "adm:imgchoose"}])
    prov = provider_name(docs[0]["name"]) if docs else base
    on = any(d.get("enabled") for d in docs)
    edit_or_send(chat_id,
        f"🎨 {prov} ({'🟢 ON' if on else '🔴 OFF'}) — pick image model\n\n"
        f"⭐ Current: {_default_image_label()}\n"
        f"{len(models)} models • page {page + 1}/{pages}\n"
        "Tap a model to make it the default image model "
        "(🔒 = hidden from users, still works).",
        reply_markup={"inline_keyboard": rows}, message_id=message_id)

def send_image_sysprompt(chat_id, message_id=None):
    cur = get_image_system_prompt()
    preview = cur if len(cur) <= 1000 else cur[:1000] + f"\n… ({len(cur)} chars total, first {IMG_SYS_MAX} used)"
    main_on = image_use_main_prompt()
    enhance_on = image_auto_enhance_on()
    size_key, size_label, _size = image_size_choice()
    wm_on = image_watermark_on()
    extend_on = image_prompt_extend_on()
    size_rows = []
    row = []
    for k, label, _s in IMAGE_SIZES:
        row.append({"text": f"{'✅ ' if k == size_key else ''}{label}",
                    "callback_data": f"adm:imgsize:{k}"})
        if len(row) == 2:
            size_rows.append(row); row = []
    if row:
        size_rows.append(row)
    edit_or_send(chat_id,
        "🎨 Image Settings\n\n"
        f"⭐ Current: {_default_image_label()}\n"
        f"📐 Size: {size_label}\n"
        f"💧 Watermark: {'ON' if wm_on else 'OFF (no watermark)'}\n"
        f"✨ Prompt extend (provider prompt optimization): "
        f"{'ON' if extend_on else 'OFF'}\n"
        "Size/watermark/prompt-extend are SenseNova official params, "
        "sent only to SenseNova providers.\n\n"
        "🎨 Image System Prompt\n\n"
        "Image models have no system role — only a prompt field. "
        "This text is prepended to every image create/edit prompt as "
        "style/instruction (e.g. 'ultra detailed, cinematic lighting, "
        "no text in image').\n\n"
        f"Current: {preview if cur else '(not set)'}\n\n"
        f"Use main chat system prompt for images: {'ON' if main_on else 'OFF'}\n"
        f"Auto-enhance prompt: {'ON' if enhance_on else 'OFF'} — short prompts "
        "(<8 words) and safety-filter rejections are expanded by a chat "
        "model into a detailed prompt, then retried once.\n"
        "⚠️ Main prompt contains persona/format rules — it can break "
        "image generation or trigger the safety filter. Keep OFF unless "
        "you really want it. Prepended text is capped at "
        f"{IMG_SYS_MAX} chars.",
        reply_markup={"inline_keyboard": [
            [{"text": "🎨 Choose Image Model", "callback_data": "adm:imgchoose",
              "style": "primary"},
             {"text": "🤖 Auto-choose", "callback_data": "adm:imgauto",
              "style": "success"}]] + size_rows + [
            [{"text": f"{'✅' if wm_on else '⬜'} 💧 Watermark: "
                      f"{'ON' if wm_on else 'OFF'}",
              "callback_data": "adm:imgwatermark"},
             {"text": f"{'✅' if extend_on else '⬜'} ✨ Prompt extend: "
                      f"{'ON' if extend_on else 'OFF'}",
              "callback_data": "adm:imgextend"}],
            [{"text": "✏️ Change Image Prompt", "callback_data": "adm:imgsyschange"}],
            [{"text": "🗑 Clear Image Prompt", "callback_data": "adm:imgsysclear"}],
            [{"text": f"{'✅' if main_on else '⬜'} Use main system prompt: "
                      f"{'ON' if main_on else 'OFF'}",
              "callback_data": "adm:imgsysmain"}],
            [{"text": f"{'✅' if enhance_on else '⬜'} 🎨 Auto-enhance prompt: "
                      f"{'ON' if enhance_on else 'OFF'}",
              "callback_data": "adm:imgsysenhance"}],
            [{"text": "⬅️ Owner Panel", "callback_data": "adm:panel"}]]},
        message_id=message_id)

def start_add_flow(chat_id, user_id, message_id=None):
    clear_state(user_id)
    set_state(user_id, step="name", mode="add")
    edit_or_send(chat_id,
         "➕ Add API Provider (1/4)\n\nSend a name for this API.\n"
         "Examples: cohere1, cohere2, openrouter, sensenova\n"
         "Letters, numbers, - and _ only. /cancel to stop.", message_id=message_id)

def handle_admin_text(msg):
    """Owner add/change flow. Returns True if the message was consumed."""
    chat_id = msg["chat"]["id"]
    user_id = msg["from"]["id"]
    text = (msg.get("text") or "").strip()
    st = get_state(user_id)
    if not st or text.startswith("/"):
        return False
    step = st.get("step")
    if step == "freelimit":
        if not text.isdigit():
            send(chat_id, "❌ Send a number only:"); return True
        set_cfg("free_limit", int(text)); clear_state(user_id)
        send(chat_id, f"✅ Free limit set: {text} prompts"); send_admin_panel(chat_id); return True
    if step == "channel":
        ch = text if text.startswith("@") else "@" + text
        set_cfg("channel", ch); clear_state(user_id)
        send(chat_id, f"✅ Channel set: {ch}\nMake sure the bot is an admin in that channel.")
        send_admin_panel(chat_id); return True
    if step == "sysprompt":
        if len(text) < 5:
            send(chat_id, "❌ Prompt is too short. Send again or /cancel:")
            return True
        set_system_prompt(text)
        clear_state(user_id)
        send(chat_id, f"✅ System prompt updated ({len(text)} chars). The bot will use this prompt from now on.")
        send_sysprompt(chat_id)
        return True
    if step == "imgsysprompt":
        if len(text) < 3:
            send(chat_id, "❌ Prompt is too short. Send again or /cancel:")
            return True
        set_cfg("image_system_prompt", text)
        clear_state(user_id)
        note = (f" Only the first {IMG_SYS_MAX} chars are prepended."
                if len(text) > IMG_SYS_MAX else "")
        send(chat_id, f"✅ Image system prompt updated ({len(text)} chars). "
                      f"It will be prepended to every image prompt.{note}")
        send_image_sysprompt(chat_id)
        return True
    if step == "name":
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", text):
            send(chat_id, "❌ Name can contain only letters, numbers, - and _ (max 30). Send again:")
            return True
        if apis.find_one({"name": text}):
            send(chat_id, f"❌ '{text}' API already exists. Send a different name, like {text}2:")
            return True
        set_state(user_id, step="base_url", name=text)
        send(chat_id,
             "➕ Add API Provider (2/4)\n\nSend the Base URL (OpenAI-compatible).\n"
             "Examples:\n• Cohere: https://api.cohere.ai/compatibility/v1\n"
             "• OpenRouter: https://openrouter.ai/api/v1\n"
             "• OpenAI: https://api.openai.com/v1")
        return True
    if step == "base_url":
        base = normalize_base(text)
        if not base.startswith(("http://", "https://")):
            send(chat_id, "❌ Base URL must start with https://. Send again:")
            return True
        set_state(user_id, step="api_key", base_url=base)
        send(chat_id,
             "➕ Add API Provider (3/4)\n\nSend the API key.\n"
             "🔒 Your key message will be deleted from chat right after I receive it.")
        return True
    if step == "api_key":
        tg("deleteMessage", chat_id=chat_id, message_id=msg["message_id"])
        set_state(user_id, step="model", api_key=text)
        send(chat_id, "🔍 Fetching models from provider…")
        models, err = fetch_models(st["base_url"], text)
        if models:
            set_state(user_id, models=models, page=0)
            send_model_picker(chat_id, user_id, 0)
        else:
            set_state(user_id, step="manual_model", models=[])
            send(chat_id,
                 f"⚠️ Could not fetch models: {err}\n\n"
                 "➕ Add API Provider (4/4)\nType the exact model name, "
                 "I will test it before saving.")
        return True
    if step == "addkey":
        tg("deleteMessage", chat_id=chat_id, message_id=msg["message_id"])
        g = group_of(st.get("prov", ""))
        if not g:
            clear_state(user_id)
            send(chat_id, "❌ Provider not found anymore.")
            return True
        first = g[0]
        send(chat_id, f"🧪 Testing new key on {provider_name(first['name'])}…")
        ok, detail = test_api(first["base_url"], text, first["model"])
        if not ok:
            send(chat_id, f"❌ Key test failed, not saved:\n{detail}\n\nSend another key or /cancel:",
                 reply_markup={"inline_keyboard": [[
                     {"text": "⬅️ Back to provider", "callback_data": f"adm:prov:{first['name']}"}]]})
            return True
        base_name = provider_name(first["name"])
        n = 1
        while apis.find_one({"name": f"{base_name}-{n:02d}"}):
            n += 1
        last = apis.find_one(sort=[("priority", -1)])
        apis.insert_one({"name": f"{base_name}-{n:02d}", "base_url": first["base_url"],
                         "api_key": text, "model": first["model"],
                         "caps": api_caps(first),
                         "use_system_prompt": provider_use_system_prompt(first),
                         "context_length": first.get("context_length"),
                         "priority": (last["priority"] + 1) if last else 1,
                         "enabled": True})
        clear_state(user_id)
        send(chat_id, f"✅ Key added to {base_name} ({len(g) + 1} keys now, auto-rotated).")
        send_provider_detail(chat_id, first["name"])
        return True
    if step == "manual_model":
        finish_model_choice(chat_id, user_id, text)
        return True
    if step == "model_rename":
        base, model = st.get("vm_base"), st.get("vm_model")
        display = model if text.lower() == "reset" else text[:60]
        entries = visible_models()
        for e in entries:
            if e["base"] == base and e["model"] == model:
                e["display"] = display
        save_visible_models(entries)
        send(chat_id, f"✅ Users will see: {display}")
        send_visible_models_screen(chat_id, user_id, st.get("vm_prov", ""),
                                   page=st.get("vm_page", 0))
        return True
    if step == "model_addmanual":
        model = text.split()[0][:120]
        base = st.get("vm_base")
        entries = visible_models()
        if not any(e["base"] == base and e["model"] == model for e in entries):
            entries.append({"base": base, "model": model, "display": model,
                            "purpose": detect_purpose(model)})
            save_visible_models(entries)
        models = st.get("vm_models") or []
        if model not in models:
            models.append(model)
            set_state(user_id, vm_models=models)
        send(chat_id, f"✅ Added and shown to users: {model}\n"
                      "Tap ✏️ Rename on it to change the display name.")
        send_visible_models_screen(chat_id, user_id, st.get("vm_prov", ""),
                                   page=st.get("vm_page", 0))
        return True
    return False

def admin_cmd(chat_id, text):
    parts = text.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    if cmd == "/addapi":
        try:
            name, base_url, api_key, model = [x.strip() for x in arg.split("|")]
        except ValueError:
            return send(chat_id, "Format:\n/addapi name|base_url|api_key|model\nExample:\n/addapi cohere|https://api.cohere.ai/compatibility/v1|KEY|command-a-plus-05-2026")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", name):
            return send(chat_id, "❌ Name can contain only letters, numbers, - and _ (max 30).")
        base_url = normalize_base(base_url)
        if not base_url.startswith(("http://", "https://")):
            return send(chat_id, "❌ Base URL must start with https://")
        send(chat_id, f"🧪 Testing '{model}'…")
        ok, detail = test_api(base_url, api_key, model)
        if not ok:
            return send(chat_id, f"❌ Test failed, not saved:\n{detail}")
        existing = apis.find_one({"name": name})
        if existing:
            prio = existing["priority"]
        else:
            last = apis.find_one(sort=[("priority", -1)])
            prio = (last["priority"] + 1) if last else 1
        apis.update_one({"name": name}, {"$set": {
            "name": name, "base_url": base_url, "api_key": api_key,
            "model": model, "caps": detect_caps(model),
            "context_length": model_context(base_url, api_key, model),
            "priority": prio, "enabled": True}}, upsert=True)
        send(chat_id, f"✅ API '{name}' tested and saved (priority {prio}, model {model})")
    elif cmd == "/listapi":
        send_api_list(chat_id)
    elif cmd == "/delapi":
        r = apis.delete_one({"name": arg.strip()})
        send(chat_id, "🗑 Deleted" if r.deleted_count else "Not found")
    elif cmd in ("/onapi", "/offapi"):
        r = apis.update_one({"name": arg.strip()}, {"$set": {"enabled": cmd == "/onapi"}})
        send(chat_id, "✅ Done" if r.matched_count else "Not found")
    elif cmd == "/stats":
        send(chat_id, stats_text())
    elif cmd == "/broadcast":
        if not arg.strip():
            return send_bc_panel(chat_id)
        bc_save_draft({"src_chat": None, "src_msg": None, "kind": "text",
                       "file_id": None, "text": arg, "entities": None,
                       "caption": None, "caption_entities": None,
                       "target": "all", "target_id": None, "forward": False,
                       "silent": False, "pin": False, "protect": False,
                       "preview": True, "buttons": [], "override_text": None})
        send(chat_id, "👆 Draft ready — choose target/options, then Send.")
        return bc_controls(chat_id)
    elif cmd == "/cancel":
        clear_state(ADMIN_ID)
        send(chat_id, "❌ Cancelled.")
    elif cmd == "/admin":
        send_admin_panel(chat_id)
    elif cmd == "/sysprompt":
        send_sysprompt(chat_id)
    elif cmd in ("/ban", "/unban"):
        try: uid = int(arg.strip())
        except ValueError: return send(chat_id, f"Format: {cmd} USER_ID")
        users.update_one({"user_id": uid}, {"$set": {"banned": cmd == "/ban"}}, upsert=True)
        send(chat_id, f"{'🚫 Banned' if cmd=='/ban' else '✅ Unbanned'} {uid}")
    elif cmd == "/users":
        lines = [f"👥 Total users: {users.count_documents({})}"]
        for u in users.find().sort("prompt_count", -1).limit(30):
            lines.append(f"{'🚫' if u.get('banned') else '•'} {u.get('name','')} @{u.get('username','')} id={u['user_id']} prompts={u.get('prompt_count',0)}")
        send(chat_id, "\n".join(lines))
    elif cmd == "/maintenance":
        cur = bool(cfg("maintenance", False)); set_cfg("maintenance", not cur)
        send(chat_id, f"🔧 Maintenance {'ON' if not cur else 'OFF'}")
    elif cmd == "/clearall":
        n = history.delete_many({}).deleted_count
        send(chat_id, f"🧹 All chats cleared. {n} messages deleted.")

def cfg(key, default=None):
    def load():
        c = config.find_one({"_id": key})
        return c.get("value", _MISSING) if c else _MISSING
    v = _cached("cfg:" + key, load)
    return default if v is _MISSING else v
def set_cfg(key, value):
    config.update_one({"_id": key}, {"$set": {"value": value}}, upsert=True)
    _cfg_cache["cfg:" + key] = (value, time.time())
CHANNEL = "@rkgamersbgmi"
FREE_PROMPTS = 5
def free_limit(): return int(cfg("free_limit", FREE_PROMPTS))
def channel_name(): return cfg("channel", CHANNEL)

_member_cache = {}
def is_member(user_id, force=False):
    hit = _member_cache.get(user_id)
    if hit and not force and time.time() - hit[1] < 300:
        return hit[0]
    try:
        r = tg("getChatMember", chat_id=channel_name(), user_id=user_id)
        ok = r.get("result", {}).get("status") in ("member", "administrator", "creator")
        _member_cache[user_id] = (ok, time.time())
        return ok
    except Exception:
        return False

_own_cache = {}
def has_own_api(user_id):
    if not user_id:
        return False
    hit = _own_cache.get(user_id)
    if hit and time.time() - hit[1] < 60:
        return hit[0]
    try:
        ok = bool(user_apis.find_one({"user_id": user_id, "enabled": True}))
    except Exception:
        return False
    _own_cache[user_id] = (ok, time.time())
    return ok

def unlimited(user_id):
    """Owner, channel members and BYOK users are never free-limit gated."""
    return user_id == ADMIN_ID or is_member(user_id) or has_own_api(user_id)

def count_prompt(user_id):
    """Only free-tier usage counts toward the limit; members/BYOK never
    accumulate a count that would block them later."""
    if not unlimited(user_id):
        users.update_one({"user_id": user_id}, {"$inc": {"prompt_count": 1}}, upsert=True)

STRINGS = {
 "en": {
  "welcome": "👋 **Welcome, {name}**\n\n🤖 **Uncensored AI**",
  "help": "❓ **Help**\n\n/start\n/settings\n/me\n/export\n/reset\n/stop",
  "join": "🔒 Your free limit is over ({limit} prompts).\n\nTo continue the conversation, join our channel:\n📢 {channel}\n\nAfter joining, tap the ✅ I Joined button.",
  "joined_ok": "✅ Welcome! You can chat unlimited now. Send your message 👇",
  "chat_start": "💬 **Let's get started!**\n\nType your question and send it — I'll reply right away. 👇",
  "banned": "🚫 You are banned from using this bot.",
  "maintenance": "🔧 The bot is under maintenance, please try again in a little while.",
  "flood": "⏳ Slow down, wait 2 seconds and send again.",
  "cleared": "🧹 History cleared",
  "empty_hist": "📭 Your history is empty.",
  "photo_fail": "⚠️ Couldn't understand the photo — the current model may not support vision.",
  "file_type": "📄 Supported: txt, md, pdf, docx, code files (py/js/json/csv/html...), photos, videos (max 3 min). Max file size 2MB.",
  "file_big": "⚠️ File too large. Max 2MB allowed.",
  "member": "✅ Channel member — unlimited chat",
  "free_used": "🎁 Free prompts: {used}/{limit} used",
 },
}
def tr(user_id, key, **kw):
    return STRINGS["en"][key].format(**kw)  # bot UI is always English

def send_join(chat_id, user_id=None):
    send(chat_id, tr(user_id, "join", limit=free_limit(), channel=channel_name()),
        reply_markup={"inline_keyboard": [
            [{"text": "📢 Join Channel", "url": "https://t.me/" + channel_name().lstrip("@"), "style": "primary"}],
            [{"text": "✅ I Joined", "callback_data": "joined", "style": "success"}]]})

def handle_my_chat_member(upd):
    chat = upd.get("chat", {})
    chat_id = chat.get("id")
    adder = upd.get("from", {}).get("id")
    status = upd.get("new_chat_member", {}).get("status")
    if status in ("member", "administrator"):
        if adder == ADMIN_ID:
            allowed_chats.update_one({"chat_id": chat_id},
                {"$set": {"chat_id": chat_id, "title": chat.get("title", ""),
                          "type": chat.get("type", "")}}, upsert=True)
            send(chat_id, "✅ Added by the owner — I am active in this group. Mention @aihackurbot or reply to my message to talk.")
        else:
            tg("leaveChat", chat_id=chat_id)
    elif status in ("left", "kicked"):
        allowed_chats.delete_one({"chat_id": chat_id})

def send_help(chat_id, user_id, message_id=None):
    text = tr(user_id, "help", limit=free_limit(), channel=channel_name())
    rows = [[{"text": "💬 Start Chatting", "callback_data": "chat", "style": "success"},
             {"text": "⚙️ Settings", "callback_data": "settings", "style": "primary"}]]
    if user_id == ADMIN_ID:
        rows.append([{"text": "👑 Admin Panel", "callback_data": "adm:panel", "style": "success"}])
    edit_or_send(chat_id, text, reply_markup={"inline_keyboard": rows}, message_id=message_id)


def speak_text(chat_id, user_id, text):
    """TTS via voice-capable API. Returns True if voice sent."""
    attempts = ordered_apis("voice", user_id)
    for api in attempts:
        if not purpose_allows(api.get("purpose") or detect_purpose(api["model"]),
                              api_caps(api), "voice"):
            continue
        t0 = time.time()
        try:
            r = SESSION.post(api["base_url"].rstrip("/") + "/audio/speech",
                headers={"Authorization": f"Bearer {api['api_key']}"},
                json={"model": api["model"], "input": text[:4000], "voice": "alloy"},
                timeout=120)
            ok = r.status_code == 200 and len(r.content) > 1000
            record_result(api, ok, r.status_code, (time.time()-t0)*1000,
                          user_id=user_id, kind="voice",
                          detail="" if ok else f"HTTP {r.status_code}")
            if ok:
                import io
                SESSION.post(f"{TG}/sendVoice", data={"chat_id": chat_id},
                    files={"voice": ("voice.mp3", io.BytesIO(r.content), "audio/mpeg")},
                    timeout=60)
                return True
        except Exception as e:
            record_result(api, False, 0, (time.time()-t0)*1000,
                          user_id=user_id, kind="voice", detail=scrub(e))
            continue
    if attempts:
        _flush_provider_failures(attempts[0].get("_req_id"))
    return False

def maybe_voice_reply(chat_id, user_id, reply):
    """Settings toggle: also send the text reply as voice. Silent skip when
    toggle off, no TTS API, or reply too long - text already delivered."""
    try:
        u = users.find_one({"user_id": user_id}, {"voice_reply": 1}) or {}
        if u.get("voice_reply") and reply and len(reply) <= 1500:
            speak_text(chat_id, user_id, clean_reply(reply))
    except Exception as e:
        print("voice reply skip:", scrub(e))

# ---------- Media handling: photo / album / video / sticker / files ----------
def _media_gate(chat_id, user_id, count=True):
    """Ban/maintenance/free-limit gate shared by all media paths.
    Returns True if blocked (message already sent). Counts 1 prompt
    unless count=False (peek only, e.g. before asking for a prompt)."""
    if user_id == ADMIN_ID:
        return False
    u = users.find_one({"user_id": user_id}) or {}
    if u.get("banned"):
        send(chat_id, tr(user_id, "banned")); return True
    if cfg("maintenance", False):
        send(chat_id, tr(user_id, "maintenance")); return True
    if u.get("prompt_count", 0) >= free_limit() and not unlimited(user_id):
        send_join(chat_id, user_id); return True
    if count:
        count_prompt(user_id)
    return False

class FileTooLarge(Exception):
    """File exceeds MAX_FILE_BYTES (checked before download)."""

def _too_big(media):
    """True if Telegram metadata says this file is over the 2MB cap."""
    return bool(media) and (media.get("file_size") or 0) > MAX_FILE_BYTES

def _reject_big(chat_id):
    return send(chat_id, "⚠️ File too large. Max 2MB allowed.")

def _pick_photo_size(sizes):
    """Largest photo size at/under 2MB, or None if every size is over.
    Sizes without file_size metadata are treated as acceptable."""
    ok = [p for p in (sizes or []) if not _too_big(p)]
    if not ok:
        return None
    return max(ok, key=lambda p: (p.get("file_size") or 0,
                                  p.get("width") or 0))

def _tg_download(file_id, timeout=60):
    f = tg("getFile", file_id=file_id)["result"]
    if (f.get("file_size") or 0) > MAX_FILE_BYTES:
        raise FileTooLarge(f"{f.get('file_size')} bytes > 2MB cap")
    raw = SESSION.get(
        f"https://api.telegram.org/file/bot{BOT_TOKEN}/{f['file_path']}",
        timeout=timeout).content
    if len(raw) > MAX_FILE_BYTES:  # metadata missing/lying: hard stop
        raise FileTooLarge(f"{len(raw)} bytes > 2MB cap")
    return raw

def _shrink_image(raw, max_dim=1024, force=False):
    """Downscale to <=max_dim JPEG q80 when large. Returns (bytes, mime).
    force=True: always re-encode as JPEG (no PNG/small passthrough) —
    image-edit APIs (SenseNova) reject some PNG/oversize inputs.
    No Pillow / unreadable image -> original bytes, jpeg mime guess."""
    try:
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(raw))
        if not force and max(im.size) <= max_dim and len(raw) <= 500_000:
            mime = "image/png" if im.format == "PNG" else "image/jpeg"
            return raw, mime
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1]); im = bg
        else:
            im = im.convert("RGB")
        im.thumbnail((max_dim, max_dim))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=80)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        return raw, "image/jpeg"

def _image_parts(raw_images, max_dim=1024):
    import base64
    parts = []
    for raw in raw_images[:10]:
        data, mime = _shrink_image(raw, max_dim)
        parts.append({"type": "image_url", "image_url": {
            "url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}})
    return parts

def _vision_reply(chat_id, user_id, hist_key, caption, raw_images, label):
    """Send images+caption to vision models (provider/model fallback via
    ordered_apis). Empty reply -> retry SAME model once with 512px images.
    Returns reply text or None. Saves history + delivers formatted reply
    with Copy button on success."""
    recent = list(history.find({"user_id": hist_key},
        {"_id": 0, "role": 1, "content": 1}).sort("ts", -1).limit(4))[::-1]
    lang = user_lang(user_id)
    base_msgs = [{"role": "system", "content": system_prompt(lang)}]
    base_msgs += [{"role": h["role"], "content": h["content"]} for h in recent]
    vision_attempts = ordered_apis("vision", user_id)
    wait_mid = None; v_start = time.time()
    for vi, api in enumerate(vision_attempts):
        for max_dim in (1024, 512):  # 2nd pass only on empty reply
            t0 = time.time()
            try:
                msgs = msgs_for_provider(base_msgs, lang, api) + \
                    [{"role": "user", "content":
                      [{"type": "text", "text": caption}]
                      + _image_parts(raw_images, max_dim)}]
                r = SESSION.post(api["base_url"].rstrip("/") + "/chat/completions",
                    headers={"Authorization": f"Bearer {api['api_key']}"},
                    json={"model": api["model"], "messages": msgs}, timeout=120)
                try:
                    data = r.json()
                except Exception:
                    data = {}
                reply = extract_reply_text(data) \
                    if r.status_code == 200 else ""
                if not reply and r.status_code == 200 and max_dim == 1024:
                    record_result(api, False, 200, (time.time() - t0) * 1000,
                                  tokens=_usage_tokens(data), user_id=user_id,
                                  kind="vision", detail="empty reply")
                    continue  # retry SAME model once with smaller images
                record_result(api, bool(reply), r.status_code,
                              (time.time() - t0) * 1000,
                              tokens=_usage_tokens(data), user_id=user_id,
                              kind="vision",
                              detail="" if reply else "no vision reply")
                if reply:
                    history.insert_many([
                        {"user_id": hist_key, "role": "user", "media": True,
                         "content": f"[{label}] {caption}", "ts": time.time()},
                        {"user_id": hist_key, "role": "assistant",
                         "content": reply, "ts": time.time()}])
                    markup = {"inline_keyboard": [[
                        {"text": "📋 Copy", "style": "success",
                         "copy_text": {"text": reply[:256]}}]]}
                    if wait_mid:
                        tg("deleteMessage", chat_id=chat_id, message_id=wait_mid)
                    deliver_reply(chat_id, caption, reply, reply_markup=markup)
                    return reply
                if wait_mid is None and vi < len(vision_attempts) - 1:
                    m = send(chat_id, wait_text(vi + 1, v_start))
                    wait_mid = (m or {}).get("result", {}).get("message_id") or 0
                break  # non-200 or still empty: next model/provider
            except Exception as e:
                record_result(api, False, 0, (time.time() - t0) * 1000,
                              user_id=user_id, kind="vision", detail=scrub(e))
                if wait_mid is None and vi < len(vision_attempts) - 1:
                    m = send(chat_id, wait_text(vi + 1, v_start))
                    wait_mid = (m or {}).get("result", {}).get("message_id") or 0
                break
    if wait_mid:
        tg("deleteMessage", chat_id=chat_id, message_id=wait_mid)
    if vision_attempts:  # all vision providers failed: alert now, not before
        _flush_provider_failures(vision_attempts[0].get("_req_id"))
    return None

# ---------- 🎨 Image create/edit (purpose=image models) ----------
def user_pref_entry(user_id):
    """User's selected visible model entry (with purpose), or None."""
    raw = (users.find_one({"user_id": user_id}, {"model_pref": 1})
           or {}).get("model_pref")
    if raw and "|" in raw:
        base, model = raw.rsplit("|", 1)
        entry = next((e for e in visible_models()
                      if e["base"] == base and e["model"] == model), None)
        if entry:
            return entry
        if user_id == ADMIN_ID and apis.find_one(
                {"base_url": base, "enabled": True}):
            # 🔒 hidden model selected by owner: still fully usable
            return {"base": base, "model": model, "display": model,
                    "purpose": detect_purpose(model), "hidden": True}
    return None

def parse_edit_caption(caption):
    """'edit: make it night' / 'edit make it night' -> prompt, else None."""
    m = re.match(r"^edit\s*(?:[:\-]\s*|\s+)(.+)$", (caption or "").strip(),
                 flags=re.I | re.S)
    return m.group(1).strip() if m and m.group(1).strip() else None

def parse_create_command(text):
    """'/create a dog' -> 'a dog'; '/create' -> ''; else None.
    In command menu ("Create image"); not in help text."""
    m = re.match(r"^/create(?:@aihackurbot)?(?:\s+(.+))?$",
                 (text or "").strip(), flags=re.I | re.S)
    return (m.group(1) or "").strip() if m else None

def image_model_available(user_id=None):
    """Any usable image-purpose model? (selected / ⭐ default / shown /
    provider primary auto-detected as image)."""
    pref = user_pref_entry(user_id) if user_id else None
    if pref and pref["purpose"] == "image":
        return True
    raw_def = cfg("default_image_model") or ""
    if "|" in raw_def:
        # starred default counts even when hidden from users, but only
        # while its provider is ON (matches ordered_apis routing)
        dbase = raw_def.rsplit("|", 1)[0].rstrip("/")
        if any(a["base_url"].rstrip("/") == dbase
               for a in apis.find({"enabled": True}, {"base_url": 1})):
            return True
    if any(e["purpose"] == "image" for e in visible_model_entries()):
        return True
    return any(detect_purpose(a["model"]) == "image"
               for a in apis.find({"enabled": True}, {"model": 1}))

def _extract_image_bytes(data):
    """OpenAI-style images response -> image bytes (b64 or url), or None."""
    import base64
    cands = []
    if isinstance(data, dict):
        for item in (data.get("data") or []):
            if isinstance(item, dict):
                cands.append(item)
        cands.append(data)
        for item in (data.get("images") or data.get("output") or []):
            if isinstance(item, dict):
                cands.append(item)
            elif isinstance(item, str):
                cands.append({"url": item})
    for c in cands:
        b64 = c.get("b64_json") or c.get("base64") or c.get("image_base64")
        if b64:
            try:
                return base64.b64decode(b64)
            except Exception:
                pass
        url = c.get("url") or c.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        if url and str(url).startswith("data:image"):
            try:
                return base64.b64decode(str(url).split(",", 1)[1])
            except Exception:
                pass
        if url and str(url).startswith(("http://", "https://")):
            try:
                r = SESSION.get(url, timeout=60)
                if r.status_code == 200 and len(r.content) > 1000:
                    return r.content
            except Exception:
                pass
    return None

_CONTENT_FILTER_RE = re.compile(
    r"inappropriate input/output|rejected for security|content[_ ]?filter|"
    r"safety filter|content[_ ]policy|moderation|"
    r"sensitive (?:image|photo|picture|input|output|content)|"
    r"blocked by.*(?:safety|filter|policy)", re.I)

def _is_content_filter(detail):
    """Provider safety/content-filter block (normal user error, not an
    outage): friendly message, stats only, never owner-alert."""
    return bool(_CONTENT_FILTER_RE.search(detail or ""))

IMAGE_CALL_BUDGET = 180   # total cap for ONE image model call (all variants)
IMAGE_TOTAL_BUDGET = 240  # watchdog: whole create/edit, then user is told
IMAGE_TICK_SECS = 5       # waiting-message elapsed update interval

def _tg_edit_wait(chat_id, message_id, text):
    """One waiting-message edit -> (ok, description, retry_after).
    Raw SESSION call with a short timeout, NOT tg(): tg() sleeps up to
    30s on a 429 and waits 30s on network errors, which froze the
    elapsed timer on screen; it also owner-alerts on edit failures.
    A ticker edit is cosmetic — never alert, never stall the ticker."""
    try:
        r = SESSION.post(f"{TG}/editMessageText", timeout=(5, 10), json={
            "chat_id": chat_id, "message_id": message_id, "text": text}).json()
    except Exception as e:
        return False, f"network: {scrub(e)}", 0
    if isinstance(r, dict) and r.get("ok"):
        return True, "", 0
    desc = str((r or {}).get("description", "edit failed")) \
        if isinstance(r, dict) else "edit failed"
    retry = 0
    if isinstance(r, dict) and r.get("error_code") == 429:
        retry = min(int((r.get("parameters") or {}).get("retry_after", 5)), 20)
    return False, desc, retry

def _image_wait_ticker(chat_id, state, wait_text, stop_event, t_start,
                       interval=IMAGE_TICK_SECS):
    """Tick elapsed seconds onto the waiting message until stop_event.
    state = {"mid": message_id, "replaced": bool} — shared with the
    caller so it deletes the CURRENT waiting message at the end.
    Never dies: every edit/send is guarded; a failed edit sends ONE
    replacement waiting message and keeps ticking on that. (Old ticker
    called tg() unguarded: a non-dict Telegram reply or any exception
    killed the daemon thread silently and the timer froze on screen,
    e.g. stuck at "(22s)" while generation ran on.)"""
    fails = 0
    while not stop_event.wait(interval):
        try:
            text = f"{wait_text} ({int(time.time() - t_start)}s)"
            mid = state.get("mid")
            if not mid:
                continue
            ok, desc, retry = _tg_edit_wait(chat_id, mid, text)
            if ok or "message is not modified" in desc.lower():
                fails = 0
                continue
            if retry:  # flood limit: back off, keep ticking after
                print(f"image ticker 429, backing off {retry}s")
                if stop_event.wait(retry):
                    break
                continue
            fails += 1
            print(f"image ticker edit failed ({fails}): {desc[:120]}")
            if not state.get("replaced"):
                # Waiting message is gone/uneditable: replace it ONCE.
                try:
                    m = send(chat_id, text)
                    new_mid = (m or {}).get("result", {}).get("message_id")
                except Exception as e:
                    new_mid = None
                    print("image ticker replacement failed:", scrub(e))
                if new_mid:
                    state["mid"] = new_mid
                    state["replaced"] = True
                    fails = 0
        except Exception as e:  # ticker must survive anything
            print("image ticker error (continuing):", scrub(e))

def _image_call(api, prompt, raw_image, budget=IMAGE_CALL_BUDGET):
    """One image attempt -> (bytes|None, status, detail).
    Edit variant 1 (official SenseNova shape): POST /images/edits JSON
    {model, images:[data-url, ...up to 5], prompt, n=1, size, watermark,
    prompt_extend, response_format} — images ARRAY, not multipart (our
    old multipart shape was wrong and 400'd). Variant 2: JSON
    /images/generations with the photo as data-URL in "image"
    (live-verified earlier, ~26s). Variant 3: multipart /images/edits
    as last fallback for other providers. Input always force-converted
    to JPEG <=1024px (PNG/1536px passthrough got 400 invalid arguments
    live). On a 400 invalid-arguments, retry that variant once with
    768px JPEG + prompt truncated to 500 chars. Create: generations.
    SenseNova-only params (size/watermark/prompt_extend/response_format)
    are sent only to SenseNova bases. TOTAL budget (default 180s) is
    shared by ALL variants — previously each variant got its own 180s,
    so one call could hang ~10min across fallbacks.
    Detail joins ALL variant errors so owner alerts show every failure,
    not just the last variant tried."""
    import io, base64
    base = api["base_url"].rstrip("/")
    hdr = {"Authorization": f"Bearer {api['api_key']}"}
    _deadline = time.time() + max(10, budget)
    def _timeout():
        # (connect, read); read shrinks as the budget burns down.
        return (10, max(5, _deadline - time.time()))

    def _data_url(data_img):
        return "data:image/jpeg;base64," + \
            base64.b64encode(data_img).decode()

    def _edits_json(data_img, pr):
        payload = {"model": api["model"], "images": [_data_url(data_img)],
                   "prompt": pr, "n": 1}
        payload.update(_sensenova_image_params(base, editing=True))
        return lambda: SESSION.post(
            base + "/images/edits", headers=hdr, timeout=_timeout(),
            json=payload)

    def _gen_ref(data_img, pr):
        payload = {"model": api["model"], "prompt": pr, "n": 1,
                   "image": _data_url(data_img)}
        payload.update(_sensenova_image_params(base, editing=True))
        return lambda: SESSION.post(
            base + "/images/generations", headers=hdr, timeout=_timeout(),
            json=payload)

    def _multipart(data_img, pr):
        return lambda: SESSION.post(
            base + "/images/edits", headers=hdr, timeout=_timeout(),
            files={"image": ("photo.jpg", io.BytesIO(data_img),
                             "image/jpeg")},
            data={"model": api["model"], "prompt": pr, "n": "1"})

    variants = []  # (name, call)
    data_img = None
    if raw_image:
        data_img, _mime = _shrink_image(raw_image, 1024, force=True)
        variants.append(("edits-json", _edits_json(data_img, prompt)))
        variants.append(("generations-json-ref",
                         _gen_ref(data_img, prompt)))
        variants.append(("edits-multipart",
                         _multipart(data_img, prompt)))
    else:
        payload = {"model": api["model"], "prompt": prompt, "n": 1}
        payload.update(_sensenova_image_params(base))
        variants.append(("generations", lambda: SESSION.post(
            base + "/images/generations", headers=hdr, timeout=_timeout(),
            json=payload)))
    status, errors = 0, []
    i = 0
    _small_retried = False
    while i < len(variants):
        name, call = variants[i]
        i += 1
        if time.time() >= _deadline:
            status = 408
            errors.append(f"{name}: timeout after {int(budget)}s budget")
            break
        try:
            r = call()
            status = r.status_code
            try:
                data = r.json()
            except Exception:
                data = {}
            img = _extract_image_bytes(data) if status == 200 else None
            if img:
                return img, status, ""
            err = data.get("error") if isinstance(data, dict) else None
            detail = (err.get("message") if isinstance(err, dict) else err) \
                or (r.text or "")[:160] or "empty image reply"
            detail = f"{name}: HTTP {status} {detail}"[:220]
            errors.append(detail)
            if _is_content_filter(detail):
                break  # safety block: other variant would block too
            if (name in ("edits-json", "generations-json-ref")
                    and not _small_retried and status == 400
                    and "invalid" in detail.lower()):
                # Shape/size/prompt-length rejection: one smaller+shorter
                # retry of the same variant before the next fallback.
                _small_retried = True
                small, _m = _shrink_image(raw_image, 768, force=True)
                factory = _edits_json if name == "edits-json" else _gen_ref
                variants.insert(i, (name + "-768",
                                    factory(small,
                                            prompt[:500].rstrip())))
                continue
            if status not in (400, 404, 405, 422, 501):
                break  # auth/rate/server: variant retry won't help
        except Exception as e:
            timed_out = isinstance(e, requests.exceptions.Timeout) \
                or time.time() >= _deadline
            status = 408 if timed_out else 0
            errors.append(f"{name}: "
                          + (f"timeout after {int(budget)}s budget"
                             if timed_out else scrub(e)))
            errors[-1] = errors[-1][:220]
            break  # timeout/network: more variants would only burn budget
    return None, status, " | ".join(errors)[:700] or "no variant tried"
def image_auto_enhance_on():
    """Owner toggle (default ON): expand short / filter-rejected image
    prompts via a chat model before calling the image model.
    SenseNova's filter rejects terse prompts ("make a dog" -> 400
    inappropriate) while detailed ones pass ("a dog running in a park")."""
    return bool(cfg("image_auto_enhance", True))

ENHANCE_SYSTEM = (
    "You expand a user's short image prompt into ONE detailed, safe image "
    "generation prompt. Output ONLY the final prompt: one paragraph, "
    "English, keep the original subject and meaning exactly, add scene, "
    "lighting, style and quality detail. No quotes, no explanation, no "
    "text or watermark in the image unless the user asked for text. "
    "For an edit instruction, write a clear edit instruction that keeps "
    "the rest of the photo unchanged.")

def enhance_image_prompt(prompt, editing=False, user_id=None, deadline=None):
    """Internal chat-model call -> detailed prompt, or None on failure.
    Best-effort: never alerts owner, never blocks image generation."""
    try:
        attempts, seen = [], set()
        for a in ordered_apis("text", None):  # no BYOK/pref: bot models
            k = (a["base_url"], a["model"])
            if k not in seen:
                seen.add(k); attempts.append(a)
        kind = "Edit instruction" if editing else "Image prompt"
        for api in attempts[:3]:
            if deadline and time.time() > deadline - 30:
                break  # leave the image model its time; suffix fallback
            t0 = time.time()
            try:
                r = SESSION.post(
                    api["base_url"].rstrip("/") + "/chat/completions",
                    headers={"Authorization": f"Bearer {api['api_key']}"},
                    json={"model": api["model"], "messages": [
                        {"role": "system", "content": ENHANCE_SYSTEM},
                        {"role": "user",
                         "content": f"{kind}: {prompt}"}]},
                    timeout=max(5, min(25, deadline - time.time()))
                    if deadline else 25)
                content, _reason = extract_delta(r.json())
                text = clean_reply(content).strip().strip('"').strip()
                text = re.sub(r"\s+", " ", text)[:700].strip()
                ok = (r.status_code == 200 and len(text) >= 20
                      and not re.match(r"(?i)(sorry|i can'?t|i cannot|"
                                       r"as an ai)\b", text))
                record_result(api, ok, r.status_code,
                              (time.time() - t0) * 1000, user_id=user_id,
                              kind="image_enhance",
                              detail=text if ok else f"HTTP {r.status_code}")
                if ok:
                    print(f"image prompt enhanced: {prompt!r} -> {text[:200]!r}")
                    return text
            except Exception as e:
                record_result(api, False, 0, (time.time() - t0) * 1000,
                              user_id=user_id, kind="image_enhance",
                              detail=scrub(e))
        if attempts:
            _discard_provider_failures(attempts[0].get("_req_id"))
    except Exception as e:
        print("enhance_image_prompt failed:", scrub(e))
    return None

def generate_image_reply(chat_id, user_id, hist_key, prompt, raw_image=None):
    """🎨 Create (prompt) or edit (photo+prompt) via image-purpose models.
    Waiting message ticks elapsed seconds every 5s; a 240s watchdog caps
    the whole thing (one model call <=180s across its variants) so the
    user is never left staring at a frozen timer. Friendly errors;
    owner alert only when every image model failed."""
    prompt = (prompt or "").strip()
    if not prompt:
        send(chat_id, "🎨 Tell me what to create/edit — send a prompt, "
                      "or a photo with a caption like: edit: make it night")
        return False
    attempts, seen = [], set()
    for a in ordered_apis("image", user_id):
        k = (a["base_url"], a["model"], a.get("name"))
        if k not in seen:
            seen.add(k); attempts.append(a)
    if not attempts:
        send(chat_id, "🎨 No image model is available right now. "
                      "Pick a 💬 chat model in Settings → 🤖 Model.")
        return False
    tg("sendChatAction", chat_id=chat_id, action="upload_photo")
    wait_text = ("🎨 Editing your image… please wait ⏳" if raw_image
                 else "🎨 Creating your image… please wait ⏳")
    t_start = time.time()
    deadline = t_start + IMAGE_TOTAL_BUDGET
    m = send(chat_id, wait_text)
    wait_state = {"mid": (m or {}).get("result", {}).get("message_id"),
                  "replaced": False}
    _wait_stop = threading.Event()
    _abandoned = threading.Event()  # watchdog fired: worker result ignored
    if wait_state["mid"]:
        threading.Thread(target=_image_wait_ticker, daemon=True,
                         args=(chat_id, wait_state, wait_text,
                               _wait_stop, t_start)).start()
    outcome = {}

    def _work():
        last_err, failures = "", []
        # Image API has no system role: owner image style/instructions
        # (and, only if owner enabled it, main chat prompt) ride inside
        # the prompt. Caption/history keep the user's original prompt.
        # Auto-enhance (owner toggle, default ON): SenseNova-style
        # filters reject terse prompts, so short prompts are expanded
        # first, and a filter rejection triggers one expand-and-retry.
        _enhance_tried = False
        def _enhanced_eff_prompt():
            nonlocal _enhance_tried
            _enhance_tried = True
            enhanced = enhance_image_prompt(
                prompt, editing=bool(raw_image), user_id=user_id,
                deadline=deadline)
            if not enhanced:  # enhance failed: detail suffix still helps
                enhanced = prompt.rstrip(".") + \
                    ", detailed, high quality, natural lighting"
                print(f"image prompt suffix fallback: {enhanced[:200]!r}")
            return effective_image_prompt(enhanced)
        if image_auto_enhance_on() and len(prompt.split()) < 8:
            eff_prompt = _enhanced_eff_prompt()
        else:
            eff_prompt = effective_image_prompt(prompt)
        for api in attempts[:8]:
          for _retry in range(2):
            remaining = deadline - time.time()
            if remaining <= 5 or _abandoned.is_set():
                failures.append("timeout: overall "
                                f"{IMAGE_TOTAL_BUDGET}s budget used")
                last_err = failures[-1]
                break
            t0 = time.time()
            img, status, detail = _image_call(
                api, eff_prompt, raw_image,
                budget=min(IMAGE_CALL_BUDGET, remaining))
            record_result(api, bool(img), status,
                          (time.time() - t0) * 1000,
                          user_id=user_id, kind="image",
                          detail="" if img else detail)
            if img:
                if _abandoned.is_set():
                    return False  # watchdog already told the user
                import io
                r = SESSION.post(f"{TG}/sendPhoto",
                    data={"chat_id": chat_id,
                          "caption": f"🎨 {prompt}"[:1000]},
                    files={"photo": ("image.jpg", io.BytesIO(img),
                                     "image/jpeg")},
                    timeout=60)
                if r.status_code == 200:
                    try:
                        history.insert_many([
                            {"user_id": hist_key, "role": "user",
                             "media": True,
                             "content": f"[image {'edit' if raw_image else 'create'}] {prompt}",
                             "ts": time.time()},
                            {"user_id": hist_key, "role": "assistant",
                             "media": True,
                             "content": "[generated image]",
                             "ts": time.time()}])
                    except Exception:
                        pass
                    return True
                last_err = f"Telegram sendPhoto HTTP {r.status_code}"
                if not _abandoned.is_set():
                    owner_alert("Image send", last_err)
                    send(chat_id, "⚠️ Image was created but could not "
                                  "be sent — please try again.")
                return False
            last_err = detail
            failures.append(detail)
            if (_retry == 0 and _is_content_filter(detail)
                    and "sensitive" not in detail.lower()
                    and image_auto_enhance_on() and not _enhance_tried
                    and deadline - time.time() > 40):
                # Prompt-filter block: expand + retry once. A "sensitive
                # image" block is about the photo itself — expanding
                # cannot help; it goes straight to the friendly filter
                # message below with no owner alert (fast, no hang).
                eff_prompt = _enhanced_eff_prompt()
                continue
            break
          if _abandoned.is_set() or deadline - time.time() <= 5:
              break
        if _abandoned.is_set():
            return False
        if failures and all(_is_content_filter(f) for f in failures):
            # Safety-filter block: normal, stats already logged above.
            # No owner alert, no provider-failure flush.
            send(chat_id, "⚠️ This request was blocked by the image "
                          "model's safety filter. Try a different "
                          "prompt/photo.")
            return False
        _flush_provider_failures(attempts[0].get("_req_id"))
        owner_alert("Image generation - all models failed", last_err,
                    throttle_key="image|alldown")
        # Friendly message for everyone (owner included): raw provider
        # detail goes only to the owner alert above, never into chat.
        timed_out = "timeout" in (last_err or "").lower()
        send(chat_id, ("⚠️ The image model took too long and timed "
                       "out — please try again in a minute."
                       if timed_out else
                       "⚠️ Sorry, the image could not be created right "
                       "now — there's a lot of rush. Please try again "
                       "in a minute")
                      + (" (full error detail sent to your owner "
                         "alerts)." if user_id == ADMIN_ID else "."))
        return False

    def _run():
        try:
            outcome["ok"] = _work()
        except Exception as e:
            outcome["error"] = e
            print("image generation crashed:", scrub(e))
    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(max(1, deadline - time.time()))
    timed_out = worker.is_alive()
    if timed_out:
        _abandoned.set()  # late result/photo from worker is ignored
    _wait_stop.set()
    if wait_state.get("mid"):
        tg("deleteMessage", chat_id=chat_id,
           message_id=wait_state["mid"])
    if timed_out:
        owner_alert("Image generation watchdog",
                    f"exceeded {IMAGE_TOTAL_BUDGET}s, user informed, "
                    f"prompt={prompt[:120]!r}",
                    throttle_key="image|watchdog")
        send(chat_id, "⚠️ The image model took too long and timed "
                      "out — please try again in a minute.")
        return False
    if "error" in outcome:
        owner_alert("Image generation crash", outcome["error"],
                    throttle_key="image|crash")
        send(chat_id, "⚠️ Sorry, the image could not be created right "
                      "now — please try again in a minute.")
        return False
    return bool(outcome.get("ok"))

def _ffmpeg_exe():
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # Render image has no ffmpeg; imageio-ffmpeg ships a static one
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

def _video_frames(raw, duration, count=4):
    """Extract up to `count` evenly spaced JPEG frames via ffmpeg.
    Returns list of bytes (empty if ffmpeg missing/fails). Temp cleaned."""
    exe = _ffmpeg_exe()
    if not exe or not raw:
        return []
    import subprocess, tempfile, os as _os
    frames = []
    with tempfile.TemporaryDirectory() as td:
        src = _os.path.join(td, "in.mp4")
        with open(src, "wb") as fh:
            fh.write(raw)
        dur = duration or 0
        if dur <= 0:  # probe duration from ffmpeg stderr
            pr = subprocess.run([exe, "-i", src], capture_output=True,
                                text=True, timeout=30)
            m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", pr.stderr or "")
            if m:
                dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 \
                    + float(m.group(3))
        n = count if dur > 8 else (2 if dur > 3 else 1)
        stamps = [dur * (i + 0.5) / n for i in range(n)] if dur else [0]
        for i, ts in enumerate(stamps):
            out = _os.path.join(td, f"f{i}.jpg")
            try:
                subprocess.run([exe, "-y", "-ss", f"{ts:.2f}", "-i", src,
                                "-frames:v", "1", "-q:v", "4", out],
                               capture_output=True, timeout=60)
                if _os.path.exists(out) and _os.path.getsize(out) > 1000:
                    with open(out, "rb") as fh:
                        frames.append(fh.read())
            except Exception:
                continue
    return frames

def _handle_video(chat_id, user_id, hist_key, msg, media, caption=None):
    """video / animation / video_note / video document."""
    caption = (caption or msg.get("caption")
               or "What is happening in this video? Describe it in detail."
               ).strip()
    duration = media.get("duration") or 0
    if duration > 180:
        return send(chat_id, "🎬 Video is too long (max 3 minutes). "
                             "Send a shorter clip.")
    if _too_big(media):
        return _reject_big(chat_id)
    if _media_gate(chat_id, user_id):
        return
    tg("sendChatAction", chat_id=chat_id, action="typing")
    try:
        raw = _tg_download(media["file_id"], timeout=120)
        frames = _video_frames(raw, duration)
        note = ""
        if not frames:  # ffmpeg missing/failed: thumbnail fallback
            thumb = media.get("thumbnail") or media.get("thumb")
            if thumb:
                frames = [_tg_download(thumb["file_id"])]
                note = ("\n\n(Note: I could only analyze the video "
                        "thumbnail, not the full video.)")
            else:
                return send(chat_id, "⚠️ Couldn't read frames from this "
                                     "video. Try sending it as a photo "
                                     "or a shorter clip.")
        q = caption + (f"\n\n(These are {len(frames)} frames from the "
                       f"video, in order.)" if len(frames) > 1 else "")
        if not _vision_reply(chat_id, user_id, hist_key, q, frames, "video"):
            send(chat_id, tr(user_id, "photo_fail"))
        elif note:
            send(chat_id, note.strip())
    except FileTooLarge:
        _reject_big(chat_id)
    except Exception as e:
        owner_alert("Video handler", e)
        send(chat_id, "⚠️ Video error, please try again.")

_ALBUMS = {}  # media_group_id -> {"msgs": [...], "timer": Timer}
_ALBUM_LOCK = threading.Lock()
def _album_add(msg):
    gid = msg["media_group_id"]
    with _ALBUM_LOCK:
        entry = _ALBUMS.setdefault(gid, {"msgs": [], "timer": None})
        entry["msgs"].append(msg)
        if entry["timer"]:
            entry["timer"].cancel()
        entry["timer"] = threading.Timer(2.0, _album_flush, args=(gid,))
        entry["timer"].daemon = True
        entry["timer"].start()

def _album_flush(gid):
    with _ALBUM_LOCK:
        entry = _ALBUMS.pop(gid, None)
    if not entry:
        return
    msgs = sorted(entry["msgs"], key=lambda m: m.get("message_id", 0))
    first = msgs[0]
    user_id = (first.get("from") or {}).get("id")
    chat_id = (first.get("chat") or {}).get("id")
    token = _gen_acquire(user_id)
    if token is None:
        return send(chat_id, "⏳ Wait for the current reply to finish, "
                             "or send /stop.")
    try:
        _handle_album(chat_id, user_id, msgs)
    except Exception as e:
        owner_alert("Album handler", e)
        send(chat_id, "⚠️ Album error, please try again.")
    finally:
        _gen_release(user_id, token)

def _handle_album(chat_id, user_id, msgs):
    first = msgs[0]
    is_group = first["chat"].get("type") in ("group", "supergroup", "channel")
    if is_group and not allowed_chats.find_one({"chat_id": chat_id}):
        return
    hist_key = f"g{chat_id}:{user_id}" if is_group else user_id
    caption = next((m.get("caption") for m in msgs if m.get("caption")), None)
    caption = (caption or "Describe these images in detail.").strip()
    caption = re.sub(r"@aihackurbot", "", caption, flags=re.I).strip() \
        or "Describe these images in detail."
    # 2MB cap per item, checked from metadata BEFORE download/gate:
    # oversized items are skipped (and counted), never processed.
    usable, skipped_big = [], 0
    for m in msgs[:10]:
        if m.get("photo"):
            size = _pick_photo_size(m["photo"])
            if size:
                usable.append(("photo", size["file_id"], m))
            else:
                skipped_big += 1
        elif m.get("document") and (m["document"].get("mime_type")
                                    or "").startswith("image/"):
            if _too_big(m["document"]):
                skipped_big += 1
            else:
                usable.append(("doc", m["document"]["file_id"], m))
        elif m.get("video"):
            if _too_big(m["video"]):
                skipped_big += 1
            else:
                usable.append(("video", m["video"]["file_id"], m))
    if not usable:
        return _reject_big(chat_id) if skipped_big else \
            send(chat_id, "⚠️ Couldn't read this album.")
    if _media_gate(chat_id, user_id):  # one prompt for the whole album
        return
    if skipped_big:
        send(chat_id, f"⚠️ Skipped {skipped_big} item(s) over 2MB "
                      f"(max 2MB per file).")
    tg("sendChatAction", chat_id=chat_id, action="typing")
    images = []
    for kind, file_id, m in usable:
        try:
            if kind == "video":
                raw = _tg_download(file_id, timeout=120)
                images += _video_frames(raw, m["video"].get("duration"))[:2]
            else:
                images.append(_tg_download(file_id))
        except FileTooLarge:
            skipped_big += 1
        except Exception as e:
            print("album part skip:", scrub(e))
    if not images:
        return _reject_big(chat_id) if skipped_big else \
            send(chat_id, "⚠️ Couldn't read this album.")
    edit_prompt = parse_edit_caption(caption)
    if edit_prompt and image_model_available(user_id):
        return generate_image_reply(chat_id, user_id, hist_key, edit_prompt,
                                    raw_image=images[0])
    if not _vision_reply(chat_id, user_id, hist_key, caption, images, "album"):
        send(chat_id, tr(user_id, "photo_fail"))

def _docx_text(raw):
    """Extract .docx text with stdlib zip+xml (no extra dependency)."""
    import io, zipfile
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paras = []
    for p in root.iter(ns + "p"):
        text = "".join(t.text or "" for t in p.iter(ns + "t"))
        if text.strip():
            paras.append(text)
    return "\n".join(paras)


def handle(msg):
    chat_id = msg["chat"]["id"]
    if msg["chat"].get("type") in ("group", "supergroup", "channel"):
        if not allowed_chats.find_one({"chat_id": chat_id}):
            return
        text0 = (msg.get("text") or msg.get("caption") or "")
        replied = (msg.get("reply_to_message") or {}).get("from", {})
        if "@aihackurbot" not in text0.lower() and not replied.get("is_bot"):
            return
        msg = dict(msg)
        if msg.get("text"):
            msg["text"] = re.sub(r"@aihackurbot", "", msg["text"], flags=re.I).strip()
        if msg.get("caption"):
            msg["caption"] = re.sub(r"@aihackurbot", "", msg["caption"], flags=re.I).strip()
    user = msg.get("from", {})
    user_id = user.get("id")
    text = (msg.get("text") or "").strip()
    if user_id and msg["chat"].get("type") == "private":
        try:  # activity tracking for broadcast Active target; returning
            # users are un-blocked (they clearly unblocked the bot)
            users.update_one({"user_id": user_id},
                {"$set": {"user_id": user_id,
                          "name": user.get("first_name", ""),
                          "username": user.get("username", ""),
                          "last_seen": time.time(), "bc_blocked": False}},
                upsert=True)
        except Exception:
            pass
        if user_id == ADMIN_ID and handle_bc_message(msg):
            return
    # group history is scoped per group+user; private history stays private
    hist_key = (f"g{chat_id}:{user_id}"
                if msg["chat"].get("type") in ("group", "supergroup", "channel")
                else user_id)
    if msg.get("document") and user_id == ADMIN_ID:
        st = get_state(user_id)
        if st.get("step") == "sysprompt":
            doc = msg["document"]
            if not doc.get("file_name", "").lower().endswith(".txt"):
                send(chat_id, "❌ Send a .txt file only for the system prompt.")
                return
            if _too_big(doc):
                return _reject_big(chat_id)
            try:
                content = _tg_download(doc["file_id"],
                                       timeout=30).decode("utf-8", "ignore").strip()
                if len(content) < 5:
                    raise ValueError("empty file")
                set_system_prompt(content)
                clear_state(user_id)
                send(chat_id, f"✅ System prompt updated from .txt file ({len(content)} chars).")
                send_sysprompt(chat_id)
            except Exception as e:
                send(chat_id, f"❌ Could not read the file: {str(e)[:200]}")
            return
    if msg.get("photo") and user_id:
        raw_caption = (msg.get("caption") or "").strip()
        caption = raw_caption or "What is in this photo? Describe it in detail."
        edit_prompt = parse_edit_caption(raw_caption)
        pref = user_pref_entry(user_id)
        img_mode = bool(edit_prompt) or (pref and pref["purpose"] == "image")
        if img_mode and not (edit_prompt or raw_caption):
            return send(chat_id, "🎨 Image model selected — send the photo "
                                 "with a caption saying what to edit, "
                                 "e.g. edit: make it night")
        if img_mode and not image_model_available(user_id):
            img_mode = False  # no image model: fall back to vision answer
        size = _pick_photo_size(msg["photo"])
        if not size:  # every size over 2MB: reject, no prompt counted
            return _reject_big(chat_id)
        if _media_gate(chat_id, user_id):
            return
        tg("sendChatAction", chat_id=chat_id, action="typing")
        try:
            img = _tg_download(size["file_id"], timeout=30)
            if img_mode:
                generate_image_reply(chat_id, user_id, hist_key,
                                     edit_prompt or raw_caption, raw_image=img)
            elif not _vision_reply(chat_id, user_id, hist_key, caption,
                                 [img], "photo"):
                send(chat_id, tr(user_id, "photo_fail"))
        except FileTooLarge:
            _reject_big(chat_id)
        except Exception as e:
            owner_alert("Photo handler", e)
            send(chat_id, "⚠️ Photo error, please try again.")
        return
    if (msg.get("video") or msg.get("animation")
            or msg.get("video_note")) and user_id:
        media = msg.get("video") or msg.get("animation") \
            or msg.get("video_note")
        return _handle_video(chat_id, user_id, hist_key, msg, media)
    if msg.get("sticker") and user_id:
        st = msg["sticker"]
        thumb = st.get("thumbnail") or st.get("thumb")
        src = thumb if (st.get("is_animated") or st.get("is_video")) \
            and thumb else st
        if _too_big(src):
            return _reject_big(chat_id)
        if _media_gate(chat_id, user_id):
            return
        tg("sendChatAction", chat_id=chat_id, action="typing")
        try:
            img = _tg_download(src["file_id"], timeout=30)
            emoji = st.get("emoji") or ""
            q = (f"Describe this sticker{(' (' + emoji + ')') if emoji else ''}"
                 " and what it expresses.")
            if not _vision_reply(chat_id, user_id, hist_key, q,
                                 [img], "sticker"):
                send(chat_id, tr(user_id, "photo_fail"))
        except FileTooLarge:
            _reject_big(chat_id)
        except Exception as e:
            owner_alert("Sticker handler", e)
            send(chat_id, "⚠️ Sticker error, please try again.")
        return
    if msg.get("document") and user_id:
        doc = msg["document"]
        if _too_big(doc):  # uniform 2MB cap, before download/gate
            return _reject_big(chat_id)
        fname = doc.get("file_name", "").lower()
        mime = (doc.get("mime_type") or "").lower()
        caption = (msg.get("caption") or "").strip()
        if mime.startswith("image/") or fname.endswith(
                (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")):
            edit_prompt = parse_edit_caption(caption)
            pref = user_pref_entry(user_id)
            img_mode = (bool(edit_prompt)
                        or (pref and pref["purpose"] == "image" and caption)) \
                and image_model_available(user_id)
            if _media_gate(chat_id, user_id):
                return
            tg("sendChatAction", chat_id=chat_id, action="typing")
            try:
                img = _tg_download(doc["file_id"], timeout=60)
                q = caption or "What is in this image? Describe it in detail."
                if img_mode:
                    generate_image_reply(chat_id, user_id, hist_key,
                                         edit_prompt or caption, raw_image=img)
                elif not _vision_reply(chat_id, user_id, hist_key, q,
                                     [img], "photo"):
                    send(chat_id, tr(user_id, "photo_fail"))
            except FileTooLarge:
                _reject_big(chat_id)
            except Exception as e:
                owner_alert("Image document handler", e)
                send(chat_id, "⚠️ Photo error, please try again.")
            return
        if mime.startswith("video/") or fname.endswith(
                (".mp4", ".mov", ".mkv", ".webm", ".avi")):
            return _handle_video(chat_id, user_id, hist_key, msg, doc,
                                 caption=caption or None)
        if mime.startswith("audio/") or fname.endswith(
                (".mp3", ".ogg", ".wav", ".m4a", ".flac", ".opus")):
            msg = dict(msg); msg["audio"] = doc  # fall into voice path
        else:
            TEXT_EXT = (".txt", ".md", ".py", ".js", ".ts", ".json", ".csv",
                        ".html", ".css", ".java", ".c", ".cpp", ".log",
                        ".xml", ".yml", ".yaml", ".sh", ".ini", ".cfg",
                        ".toml", ".rs", ".go", ".php", ".rb", ".sql")
            if fname.endswith((".xlsx", ".xls")):
                return send(chat_id, "📊 Excel files are not supported yet. "
                                     "Export as CSV and send that instead.")
            if not (fname.endswith(TEXT_EXT + (".pdf", ".docx"))
                    or mime.startswith("text/")
                    or mime in ("application/json", "application/xml")):
                return send(chat_id, tr(user_id, "file_type"))
            if _media_gate(chat_id, user_id):
                return
            tg("sendChatAction", chat_id=chat_id, action="typing")
            try:
                raw = _tg_download(doc["file_id"], timeout=60)
                if fname.endswith(".pdf"):
                    try:
                        import io
                        from pypdf import PdfReader
                        content = "\n".join((p.extract_text() or "")
                            for p in PdfReader(io.BytesIO(raw)).pages)
                    except ImportError:
                        return send(chat_id, "⚠️ PDF support is not "
                                             "installed on the server yet.")
                    except Exception as e:
                        owner_alert("PDF read", e)
                        return send(chat_id, "⚠️ Could not read this PDF "
                                             "(it may be scanned/image-only).")
                    if not content.strip():
                        return send(chat_id, "⚠️ No readable text in this "
                                             "PDF (scanned/image-only?).")
                elif fname.endswith(".docx"):
                    try:
                        content = _docx_text(raw)
                    except Exception as e:
                        owner_alert("DOCX read", e)
                        return send(chat_id, "⚠️ Could not read this DOCX file.")
                    if not content.strip():
                        return send(chat_id, "⚠️ No readable text in this DOCX.")
                else:
                    content = raw.decode("utf-8", "ignore")
                q = caption or "Summarize this file and give the main points."
                reply = ai_reply(user_id, f"{q}\n\n--- FILE ---\n{content}",
                                 hist_key=hist_key, store=False)
                history.insert_many([
                    {"user_id": hist_key, "role": "user", "media": True,
                     "content": f"{q} [file: {doc.get('file_name', 'file')}]",
                     "ts": time.time()},
                    {"user_id": hist_key, "role": "assistant",
                     "content": reply, "ts": time.time()}])
                deliver_reply(chat_id, q, reply)
            except FileTooLarge:
                _reject_big(chat_id)
            except Exception as e:
                owner_alert("File handler", e)
                send(chat_id, "⚠️ File error, please try again.")
            return
    if (msg.get("voice") or msg.get("audio")) and user_id:
        media = msg.get("voice") or msg.get("audio")
        if _too_big(media):
            return _reject_big(chat_id)
        if (media.get("duration") or 0) > 300:
            return send(chat_id, "🎙 Voice is too long (max 5 minutes). Send a shorter one.")
        if _media_gate(chat_id, user_id):
            return
        tg("sendChatAction", chat_id=chat_id, action="typing")
        try:
            audio = _tg_download(media["file_id"], timeout=30)
            transcript = None
            audio_attempts = ordered_apis("audio", user_id)
            for api in audio_attempts:
                if not purpose_allows(api.get("purpose")
                                      or detect_purpose(api["model"]),
                                      api_caps(api), "audio"):
                    continue
                t0 = time.time()
                try:
                    import io
                    r = SESSION.post(api["base_url"].rstrip("/") + "/audio/transcriptions",
                        headers={"Authorization": f"Bearer {api['api_key']}"},
                        files={"file": ("voice.ogg", io.BytesIO(audio), "audio/ogg")},
                        data={"model": api["model"]}, timeout=120)
                    transcript = (r.json().get("text") or "").strip()
                    record_result(api, bool(transcript), r.status_code,
                                  (time.time()-t0)*1000, user_id=user_id,
                                  kind="audio", detail="empty transcript" if not transcript else "")
                    if transcript:
                        break
                except Exception as e:
                    record_result(api, False, 0, (time.time()-t0)*1000,
                                  user_id=user_id, kind="audio", detail=scrub(e))
                    continue
            if transcript:
                send(chat_id, f"🎤 _{transcript}_")
                if not ai_stream(chat_id, user_id, transcript, hist_key=hist_key):
                    deliver_reply(chat_id, transcript, ai_reply(user_id, transcript, hist_key=hist_key))
            else:
                if audio_attempts:
                    _flush_provider_failures(audio_attempts[0].get("_req_id"))
                send(chat_id, "⚠️ Could not understand the voice — the admin needs to add an audio/Whisper model and set it as the ⭐ Audio default.")
        except FileTooLarge:
            _reject_big(chat_id)
        except Exception as e:
            owner_alert("Voice handler", e)
            send(chat_id, "⚠️ Voice error, please try again.")
        return
    if not text:
        return
    users.update_one({"user_id": user_id},
        {"$set": {"user_id": user_id, "name": user.get("first_name", ""),
                  "username": user.get("username", "")}}, upsert=True)
    text = re.sub(r"^(/[A-Za-z_]+)@aihackurbot\b", r"\1", text, flags=re.I)
    cmd0 = text.split()[0].lower() if text.split() else ""
    if text in ("⚙️ Settings", "🧹 Reset Chat", "❓ Help", "👑 Admin Panel"):
        if text == "⚙️ Settings":
            return send_settings(chat_id, user_id)
        if text == "🧹 Reset Chat":
            history.delete_many({"user_id": hist_key})
            return send(chat_id, tr(user_id, "cleared"))
        if text == "❓ Help":
            return send_help(chat_id, user_id)
        if user_id == ADMIN_ID:
            return send_admin_panel(chat_id)
        return send(chat_id, "🔒 Owner only.")
    if cmd0 == "/start":
        name = user.get("first_name", "friend")
        rows = [[{"text": "💬 Start Chatting", "callback_data": "chat", "style": "success"},
                 {"text": "❓ Help", "callback_data": "help", "style": "primary"}],
                [{"text": "⚙️ Settings", "callback_data": "settings", "style": "primary"},
                 {"text": "👤 My Profile", "callback_data": "me", "style": "primary"}],
                [{"text": "🤖 Model", "callback_data": "model", "style": "primary"}]]
        if user_id != ADMIN_ID and not is_member(user_id):
            rows.append([{"text": "📢 Join Channel", "url": "https://t.me/" + channel_name().lstrip("@"), "style": "primary"}])
        if user_id == ADMIN_ID:
            rows.append([{"text": "👑 Admin Panel", "callback_data": "adm:panel", "style": "success"}])
        return send_rich(chat_id, tr(user_id, "welcome", name=name, limit=free_limit()),
                    reply_markup={"inline_keyboard": rows})
    if cmd0 == "/help":
        return send_help(chat_id, user_id)
    if cmd0 in ("/settings", "/language", "/lang"):
        return send_settings(chat_id, user_id)
    if cmd0 == "/me":
        u = users.find_one({"user_id": user_id}) or {}
        member = tr(user_id, "member") if unlimited(user_id) else tr(
            user_id, "free_used", used=u.get("prompt_count", 0), limit=free_limit())
        return send(chat_id, f"👤 {u.get('name','')}\nID: {user_id}\n🌐 Language: {LANGUAGES.get(user_lang(user_id),('English',))[0]}\n{member}\n💬 Saved messages: {history.count_documents({'user_id': user_id})}")
    if cmd0 == "/export":
        if msg["chat"].get("type") != "private":
            return send(chat_id, "🔒 Chat export is private — send /export in a direct chat with me.")
        hist = list(history.find({"user_id": user_id},
                    {"_id": 0, "role": 1, "content": 1}).sort("ts", 1))
        if not hist:
            return send(chat_id, tr(user_id, "empty_hist"))
        data = "\n\n".join(f"{'You' if h['role']=='user' else 'AI'}: {h['content']}" for h in hist)
        import io
        SESSION.post(f"{TG}/sendDocument", data={"chat_id": chat_id, "caption": "📄 Your chat history"},
            files={"document": ("chat-history.md", io.BytesIO(data.encode()), "text/markdown")}, timeout=30)
        return
    if cmd0 == "/stop":
        drafts = ACTIVE.get(user_id) or set()
        if drafts:
            STOPPED.update(drafts)
            return send(chat_id, "⏹ Stopping…")
        return send(chat_id, "Nothing is generating right now.")
    if cmd0 == "/reset":
        history.delete_many({"user_id": hist_key})
        return send(chat_id, tr(user_id, "cleared"))
    if cmd0 == "/cancel":
        clear_state(user_id)
        return send(chat_id, "❌ Cancelled.")
    create_prompt = parse_create_command(text)
    if create_prompt is not None:
        if not create_prompt:
            if _media_gate(chat_id, user_id, count=False):
                return
            set_state(user_id, step="create_prompt")
            return send(chat_id, "🎨 Send the prompt — /cancel to stop.")
        clear_state(user_id)
        if _media_gate(chat_id, user_id):
            return
        return generate_image_reply(chat_id, user_id, hist_key,
                                    create_prompt)
    st = get_state(user_id)
    if st.get("step") == "create_prompt" and not text.startswith("/"):
        clear_state(user_id)
        if time.time() - (st.get("updated_at") or 0) <= 3600:
            if _media_gate(chat_id, user_id):
                return
            return generate_image_reply(chat_id, user_id, hist_key, text)
        # stale (>1h): fall through to normal chat
    if text.startswith("/") and user_id == ADMIN_ID:
        return admin_cmd(chat_id, text)
    if text.startswith("/"):
        return send(chat_id, "❓ Unknown command. See /help.")
    if handle_myai_text(msg):
        return
    if user_id == ADMIN_ID and handle_admin_text(msg):
        return
    if user_id != ADMIN_ID:
        u = users.find_one({"user_id": user_id}) or {}
        if u.get("banned"):
            return send(chat_id, tr(user_id, "banned"))
        if cfg("maintenance", False):
            return send(chat_id, tr(user_id, "maintenance"))
        count = u.get("prompt_count", 0)
        if count >= free_limit() and not unlimited(user_id):
            return send_join(chat_id, user_id)
        count_prompt(user_id)
    tg("setMessageReaction", chat_id=chat_id, message_id=msg["message_id"],
       reaction=[{"type": "emoji", "emoji": "👀"}])
    tg("sendChatAction", chat_id=chat_id, action="typing")
    pref = user_pref_entry(user_id)
    if pref and pref["purpose"] == "image":
        return generate_image_reply(chat_id, user_id, hist_key, text)
    if not ai_stream(chat_id, user_id, text, hist_key=hist_key):
        deliver_reply(chat_id, text, ai_reply(user_id, text, hist_key=hist_key))

def send_myai_picker(chat_id, user_id, page=0, message_id=None):
    st = get_state(user_id); models = st.get("models", [])
    pages = max(1, (len(models) + MODELS_PER_PAGE - 1) // MODELS_PER_PAGE)
    page = min(max(page, 0), pages - 1); set_state(user_id, page=page)
    rows = [[{"text": m[:55], "callback_data": f"myai:model:{i}"}]
            for i, m in enumerate(models[page*MODELS_PER_PAGE:(page+1)*MODELS_PER_PAGE],
                                  start=page*MODELS_PER_PAGE)]
    nav = []
    if page > 0: nav.append({"text": "⬅️ Prev", "callback_data": f"myai:page:{page-1}"})
    if page < pages - 1: nav.append({"text": "Next ➡️", "callback_data": f"myai:page:{page+1}"})
    if nav: rows.append(nav)
    rows.append([{"text": "✍️ Type model manually", "callback_data": "myai:manual"}])
    edit_or_send(chat_id, f"🤖 Choose a model ({len(models)} models, page {page+1}/{pages})",
                 reply_markup={"inline_keyboard": rows}, message_id=message_id)

def finish_myai(chat_id, user_id, model, message_id=None):
    st = get_state(user_id)
    if not st.get("base_url") or not st.get("api_key") or not st.get("name"):
        return edit_or_send(chat_id, "❌ Session expired. Start again from Settings → My AI.",
                            message_id=message_id)
    edit_or_send(chat_id, f"🧪 Testing '{model}'…", message_id=message_id)
    ok, detail = test_api(st["base_url"], st["api_key"], model)
    if not ok:
        return edit_or_send(chat_id, f"❌ Test failed:\n{detail}\n\nChoose another model or /cancel",
                            message_id=message_id)
    if st.get("mode") == "change":
        user_apis.update_many(
            {"user_id": user_id, "base_url": st["base_url"], "model": st.get("old_model")},
            {"$set": {"model": model, "caps": detect_caps(model),
                      "context_length": model_context(st["base_url"], st["api_key"], model)}})
        clear_state(user_id)
        return send_myai_provider_detail(chat_id, user_id, st.get("prov") or st["name"],
                                         message_id=message_id)
    user_apis.update_one({"user_id": user_id, "name": st["name"]},
        {"$set": {"user_id": user_id, "name": st["name"], "base_url": st["base_url"],
                  "api_key": st["api_key"], "model": model, "caps": detect_caps(model),
                  "context_length": model_context(st["base_url"], st["api_key"], model),
                  "enabled": True}}, upsert=True)
    clear_state(user_id)
    send(chat_id, f"✅ Your API '{st['name']}' is connected! Your chat will now run on your model, without limits.")
    send_myai_detail(chat_id, user_id, st["name"])

def handle_myai_text(msg):
    chat_id = msg["chat"]["id"]; user_id = msg["from"]["id"]
    text = (msg.get("text") or "").strip()
    st = get_state(user_id)
    if not st or not str(st.get("step", "")).startswith("myai") or text.startswith("/"):
        return False
    step = st["step"]
    if step == "myai_name":
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", text):
            send(chat_id, "❌ Name can contain only letters, numbers, - and _ (max 30):"); return True
        set_state(user_id, step="myai_base", name=text)
        send(chat_id, "➕ Add My API (2/4)\n\nSend the base URL (OpenAI-compatible).\nExample: https://api.openai.com/v1")
        return True
    if step == "myai_base":
        base = normalize_base(text)
        if not base.startswith(("http://", "https://")):
            send(chat_id, "❌ Base URL must start with https://:"); return True
        set_state(user_id, step="myai_key", base_url=base)
        send(chat_id, "➕ Add My API (3/4)\n\nSend your API key. I will delete the message containing the key.")
        return True
    if step == "myai_key":
        tg("deleteMessage", chat_id=chat_id, message_id=msg["message_id"])
        set_state(user_id, step="myai_pick", api_key=text)
        models, err = fetch_models(st["base_url"], text)
        if not models:
            set_state(user_id, step="myai_model")
            send(chat_id, f"➕ Add My API (4/4)\n\nCould not fetch models ({err}). Type the model name:")
            return True
        set_state(user_id, models=models, page=0)
        send_myai_picker(chat_id, user_id, 0)
        return True
    if step == "myai_model":
        finish_myai(chat_id, user_id, text)
        return True
    if step == "myai_addkey":
        tg("deleteMessage", chat_id=chat_id, message_id=msg["message_id"])
        g = myai_group_of(user_id, st.get("prov", ""))
        if not g:
            clear_state(user_id)
            send(chat_id, "❌ Provider not found. Start again from Settings → My AI.")
            return True
        first = g[0]
        ok, detail = test_api(first["base_url"], text, first["model"])
        if not ok:
            send(chat_id, f"❌ Key test failed: {detail}\nSend another key or /cancel")
            return True
        base_name = provider_name(first["name"])
        taken = {a["name"] for a in user_apis.find({"user_id": user_id}, {"name": 1})}
        n = 1
        while f"{base_name}-{n:02d}" in taken:
            n += 1
        user_apis.insert_one({"user_id": user_id, "name": f"{base_name}-{n:02d}",
            "base_url": first["base_url"], "api_key": text, "model": first["model"],
            "caps": api_caps(first), "context_length": first.get("context_length"),
            "use_system_prompt": provider_use_system_prompt(first),
            "enabled": True})
        clear_state(user_id)
        send(chat_id, f"✅ Key added to {base_name}. Keys rotate automatically.")
        send_myai_provider_detail(chat_id, user_id, first["name"])
        return True
    return False

def handle_callback(cb):
    data = cb.get("data", "")
    if data == "regen":
        uid = cb.get("from", {}).get("id")
        cid = cb["message"]["chat"]["id"]
        tg("answerCallbackQuery", callback_query_id=cb["id"], text="🔄 Regenerating...")
        u = users.find_one({"user_id": uid}) or {}
        last = u.get("last_prompt")
        if uid != ADMIN_ID and (u.get("banned") or cfg("maintenance", False)):
            return send(cid, tr(uid, "banned" if u.get("banned") else "maintenance"))
        if last and (unlimited(uid) or u.get("prompt_count", 0) < free_limit()):
            if uid != ADMIN_ID:
                count_prompt(uid)
            hk = (f"g{cid}:{uid}" if cb["message"]["chat"].get("type")
                  in ("group", "supergroup", "channel") else uid)
            if not ai_stream(cid, uid, last, hist_key=hk):
                send(cid, ai_reply(uid, last, hist_key=hk))
        elif last:
            send_join(cid, uid)
        return
    if data == "voicereply":
        uid = cb.get("from", {}).get("id")
        cid = cb["message"]["chat"]["id"]
        u = users.find_one({"user_id": uid}, {"voice_reply": 1}) or {}
        users.update_one({"user_id": uid},
            {"$set": {"user_id": uid, "voice_reply": not u.get("voice_reply")}},
            upsert=True)
        tg("answerCallbackQuery", callback_query_id=cb["id"],
           text="🎙 Voice reply " + ("OFF" if u.get("voice_reply") else "ON"))
        return send_settings(cid, uid, message_id=cb["message"]["message_id"])
    if data == "joined":
        tg("answerCallbackQuery", callback_query_id=cb["id"])
        uid = cb.get("from", {}).get("id")
        cid = cb["message"]["chat"]["id"]
        if is_member(uid, force=True):
            send(cid, tr(uid, "joined_ok"))
        else:
            send_join(cid, uid)
        return
    user_id = cb.get("from", {}).get("id")
    msg = cb.get("message", {})
    chat_id = msg.get("chat", {}).get("id")
    mid = msg.get("message_id")
    if data == "help":
        tg("answerCallbackQuery", callback_query_id=cb["id"])
        return send_help(chat_id, user_id, message_id=mid)
    if data == "chat":
        tg("answerCallbackQuery", callback_query_id=cb["id"])
        return edit_or_send(chat_id, tr(user_id, "chat_start"),
            message_id=mid)
    if data == "me":
        tg("answerCallbackQuery", callback_query_id=cb["id"])
        u = users.find_one({"user_id": user_id}) or {}
        member = "✅ Channel member" if user_id == ADMIN_ID or is_member(user_id) else "👤 Standard user"
        return edit_or_send(chat_id,
            f"👤 **My Profile**\n\n"
            f"• Name: {u.get('name','')}\n• ID: `{user_id}`\n"
            f"• 🌐 Language: {LANGUAGES.get(user_lang(user_id),('English',))[0]}\n"
            f"• {member}\n"
            f"• 💬 Saved messages: {history.count_documents({'user_id': user_id})}",
            reply_markup={"inline_keyboard":[[{"text":"⚙️ Settings","callback_data":"settings","style":"primary"},
                                              {"text":"❓ Help","callback_data":"help","style":"primary"}]]},
            message_id=mid)
    if data == "myai" or data.startswith("myai:"):
        tg("answerCallbackQuery", callback_query_id=cb["id"])
        if data == "myai":
            return send_myai(chat_id, user_id, message_id=mid)
        parts = data.split(":", 2); action = parts[1]; arg = parts[2] if len(parts) > 2 else ""
        if action == "add":
            clear_state(user_id)  # never reuse a stale key/base_url from an old flow
            set_state(user_id, step="myai_name")
            return edit_or_send(chat_id, "➕ Add My API (1/4)\n\nSend a name for your API, e.g. myapi", message_id=mid)
        if action in ("api", "prov"):
            return send_myai_provider_detail(chat_id, user_id, arg, message_id=mid)
        if action == "addkey":
            g = myai_group_of(user_id, arg)
            if not g:
                return send_myai(chat_id, user_id, message_id=mid)
            clear_state(user_id)
            set_state(user_id, step="myai_addkey", prov=g[0]["name"])
            return edit_or_send(chat_id,
                f"➕ Add key to {provider_name(g[0]['name'])} ({g[0]['model']})\n\n"
                "Send the new API key. It will be tested before saving and "
                "rotated automatically with your other keys.\n"
                "🔒 Your key message will be deleted from chat. /cancel to stop.",
                reply_markup={"inline_keyboard": [[
                    {"text": "⬅️ Back", "callback_data": f"myai:prov:{g[0]['name']}"}]]},
                message_id=mid)
        if action == "keytoggle":
            a = user_apis.find_one({"user_id": user_id, "name": arg})
            if a:
                user_apis.update_one({"user_id": user_id, "name": arg},
                                     {"$set": {"enabled": not a.get("enabled")}})
            return send_myai_provider_detail(chat_id, user_id, arg, message_id=mid)
        if action == "keydel":
            g = myai_group_of(user_id, arg)
            if len(g) <= 1:
                return edit_or_send(chat_id,
                    "❌ This is the provider's only key. Delete the whole provider instead.",
                    reply_markup={"inline_keyboard": [[
                        {"text": "⬅️ Back", "callback_data": f"myai:prov:{arg}"}]]},
                    message_id=mid)
            a = next(x for x in g if x["name"] == arg)
            return edit_or_send(chat_id,
                f"🗑 Delete this {provider_name(arg)} key ({mask_key(a['api_key'])})? "
                f"{len(g) - 1} keys will remain.",
                reply_markup={"inline_keyboard": [[
                    {"text": "✅ Yes, delete", "callback_data": f"myai:keydelok:{arg}"},
                    {"text": "❌ No", "callback_data": f"myai:prov:{g[0]['name']}"}]]},
                message_id=mid)
        if action == "keydelok":
            g = myai_group_of(user_id, arg)
            if len(g) > 1:
                user_apis.delete_one({"user_id": user_id, "name": arg})
                nxt = g[0]["name"] if g[0]["name"] != arg else g[1]["name"]
                return send_myai_provider_detail(chat_id, user_id, nxt, message_id=mid)
            return send_myai(chat_id, user_id, message_id=mid)
        if action == "toggle":
            g = myai_group_of(user_id, arg)
            if g:
                turn_on = not any(a.get("enabled") for a in g)
                user_apis.update_many(
                    {"user_id": user_id, "base_url": g[0]["base_url"], "model": g[0]["model"]},
                    {"$set": {"enabled": turn_on}})
            return send_myai_provider_detail(chat_id, user_id, arg, message_id=mid)
        if action == "sysptoggle":
            g = myai_group_of(user_id, arg)
            if g:
                user_apis.update_many(
                    {"user_id": user_id, "base_url": g[0]["base_url"]},
                    {"$set": {"use_system_prompt":
                              not provider_use_system_prompt(g[0])}})
            return send_myai_provider_detail(chat_id, user_id, arg, message_id=mid)
        if action == "del":
            g = myai_group_of(user_id, arg)
            return edit_or_send(chat_id,
                f"🗑 Delete provider {provider_name(arg)} with all {len(g)} keys? "
                "This cannot be undone.",
                reply_markup={"inline_keyboard": [[
                    {"text": "✅ Yes, delete", "callback_data": f"myai:delok:{arg}"},
                    {"text": "❌ No", "callback_data": f"myai:prov:{arg}"}]]},
                message_id=mid)
        if action == "delok":
            g = myai_group_of(user_id, arg)
            if g:
                user_apis.delete_many({"user_id": user_id,
                    "base_url": g[0]["base_url"], "model": g[0]["model"]})
            return send_myai(chat_id, user_id, message_id=mid)
        if action == "test":
            g = myai_group_of(user_id, arg)
            a = next((x for x in g if x.get("enabled")), g[0]) if g else None
            ok, detail = test_api(a["base_url"], a["api_key"], a["model"]) if a else (False, "not found")
            return edit_or_send(chat_id, f"{'✅ Working' if ok else '❌ Failed'}: {detail}",
                reply_markup={"inline_keyboard":[[{"text":"⬅️ Back","callback_data":f"myai:prov:{arg}"}]]},
                message_id=mid)
        if action == "models":
            g = myai_group_of(user_id, arg)
            a = next((x for x in g if x.get("enabled")), g[0]) if g else None
            models, err = fetch_models(a["base_url"], a["api_key"]) if a else ([], "not found")
            if not a:
                return edit_or_send(chat_id, "❌ API not found.", message_id=mid)
            if not models:
                set_state(user_id, step="myai_model", name=arg, mode="change",
                          prov=g[0]["name"], old_model=g[0]["model"],
                          base_url=a["base_url"], api_key=a["api_key"])
                return edit_or_send(chat_id, f"❌ Could not fetch models: {err}\nType the model name:",
                    message_id=mid)
            set_state(user_id, step="myai_pick", name=arg, models=models, page=0,
                      mode="change", prov=g[0]["name"], old_model=g[0]["model"],
                      base_url=a["base_url"], api_key=a["api_key"])
            return send_myai_picker(chat_id, user_id, 0, message_id=mid)
        if action == "page":
            return send_myai_picker(chat_id, user_id,
                                    int(arg) if arg.lstrip("-").isdigit() else 0,
                                    message_id=mid)
        if action == "model":
            models = get_state(user_id).get("models", [])
            if not arg.isdigit() or int(arg) >= len(models):
                return edit_or_send(chat_id, "❌ Session expired. Start again from Settings → My AI.",
                                    message_id=mid)
            return finish_myai(chat_id, user_id, models[int(arg)], message_id=mid)
        if action == "manual":
            set_state(user_id, step="myai_model", name=get_state(user_id).get("name"))
            return edit_or_send(chat_id, "✍️ Type the model name:", message_id=mid)
        return
    if data == "model" or data.startswith("model:"):
        parts = data.split(":")
        if len(parts) >= 3 and parts[1] == "page" and parts[2].isdigit():
            tg("answerCallbackQuery", callback_query_id=cb["id"])
            return send_model_switcher(chat_id, user_id, message_id=mid,
                                       page=int(parts[2]))
        _toast = None
        _arg = parts[2] if len(parts) >= 3 else ""
        if _arg.isdigit():
            _entries = cached_switcher_entries(user_id)
            if int(_arg) < len(_entries):
                _e = _entries[int(_arg)]
                if not (_e.get("hidden") and user_id != ADMIN_ID):
                    _toast = (f"{PURPOSE_ICON[_e['purpose']]} {_e['display']} selected"
                              + (" — send a prompt to create, photo+caption to edit"
                                 if _e["purpose"] == "image" else ""))[:190]
        tg("answerCallbackQuery", callback_query_id=cb["id"],
           **({"text": _toast} if _toast else {}))
        if data == "model":
            return send_model_switcher(chat_id, user_id, message_id=mid)
        arg = _arg
        if arg == "auto":
            users.update_one({"user_id": user_id},
                             {"$set": {"user_id": user_id, "model_pref": None}}, upsert=True)
        elif arg.isdigit():
            entries = cached_switcher_entries(user_id)
            if int(arg) < len(entries):
                e = entries[int(arg)]
                if e.get("hidden") and user_id != ADMIN_ID:
                    return send_model_switcher(chat_id, user_id, message_id=mid)
                users.update_one({"user_id": user_id},
                    {"$set": {"user_id": user_id,
                              "model_pref": f"{e['base']}|{e['model']}"}}, upsert=True)
        return send_model_switcher(chat_id, user_id, message_id=mid)
    if data == "settings":
        tg("answerCallbackQuery", callback_query_id=cb["id"])
        return send_settings(chat_id, user_id, message_id=mid)
    if data.startswith("lang:"):
        code = data.split(":", 1)[1]
        if code not in LANGUAGES:
            return tg("answerCallbackQuery", callback_query_id=cb["id"], text="Unknown language")
        users.update_one({"user_id": user_id},
                         {"$set": {"user_id": user_id, "lang": code}}, upsert=True)
        _lang_cache[user_id] = (code, time.time())
        label = LANGUAGES[code][0]
        tg("answerCallbackQuery", callback_query_id=cb["id"], text=f"Language set to {label}")
        return send_settings(chat_id, user_id, message_id=msg.get("message_id"))
    if data.startswith("adm:"):
        if user_id != ADMIN_ID:
            return tg("answerCallbackQuery", callback_query_id=cb["id"],
                      text="🔒 Owner only", show_alert=True)
        tg("answerCallbackQuery", callback_query_id=cb["id"])
        parts = data.split(":", 2)
        action = parts[1]
        arg = parts[2] if len(parts) > 2 else ""
        if action == "panel":
            send_admin_panel(chat_id, message_id=mid)
        elif action.startswith("bc"):
            handle_bc_callback(action, arg, chat_id, mid)
        elif action == "add":
            start_add_flow(chat_id, user_id, message_id=mid)
        elif action == "list":
            send_api_list(chat_id, message_id=mid)
        elif action == "clearall":
            edit_or_send(chat_id,
                f"🧹 Delete chat history for ALL users?\nMessages: {history.count_documents({})}\nThis cannot be undone.",
                reply_markup={"inline_keyboard": [[
                    {"text": "✅ Yes, clear all", "callback_data": "adm:clearallok"},
                    {"text": "❌ No", "callback_data": "adm:panel"}]]},
                message_id=mid)
        elif action == "clearallok":
            n = history.delete_many({}).deleted_count
            edit_or_send(chat_id, f"🧹 All chats cleared. {n} messages deleted.",
                reply_markup={"inline_keyboard":[[{"text":"⬅️ Owner Panel","callback_data":"adm:panel"}]]},
                message_id=mid)
        elif action == "users":
            lines = ["👥 Users (latest 30)\n"]
            for u in users.find().sort("prompt_count", -1).limit(30):
                lines.append(f"{'🚫' if u.get('banned') else '•'} {u.get('name','')} @{u.get('username','')} id={u['user_id']} prompts={u.get('prompt_count',0)}")
            lines.append("\n/ban USER_ID  •  /unban USER_ID")
            edit_or_send(chat_id, "\n".join(lines),
                reply_markup={"inline_keyboard":[[{"text":"⬅️ Owner Panel","callback_data":"adm:panel"}]]},
                message_id=mid)
        elif action == "maint":
            cur = bool(cfg("maintenance", False))
            set_cfg("maintenance", not cur)
            edit_or_send(chat_id, f"🔧 Maintenance mode: {'ON — replies to users are paused' if not cur else 'OFF — bot is normal'}",
                reply_markup={"inline_keyboard":[[{"text":"⬅️ Owner Panel","callback_data":"adm:panel"}]]},
                message_id=mid)
        elif action == "antispam":
            cur = antispam_on(); set_cfg("antispam", not cur)
            if cur:  # turning OFF clears active cooldowns immediately
                with _spam_lock:
                    _spam.clear()
            edit_or_send(chat_id, f"🛡️ Anti-spam: {'OFF — no rate limits' if cur else 'ON — mass-message protection active'}",
                reply_markup={"inline_keyboard":[[{"text":"⬅️ Owner Panel","callback_data":"adm:panel"}]]},
                message_id=mid)
        elif action == "freelimit":
            set_state(user_id, step="freelimit")
            edit_or_send(chat_id, f"🎁 Current free limit: {free_limit()} prompts\nSend a new number (0 = join required from the first prompt):",
                message_id=mid)
        elif action == "channel":
            set_state(user_id, step="channel")
            edit_or_send(chat_id, f"📢 Current channel: {channel_name()}\nSend the new channel username, e.g. @rkgamersbgmi",
                message_id=mid)
        elif action == "sysptoggle":
            g = group_of(arg)
            if g:
                # whole provider = every key doc on this base_url, so all
                # its models/keys share one toggle state
                apis.update_many({"base_url": g[0]["base_url"]},
                                 {"$set": {"use_system_prompt":
                                           not provider_use_system_prompt(g[0])}})
            send_provider_detail(chat_id, arg, message_id=mid)
        elif action == "cap":
            nm, cap = arg.rsplit(":", 1)
            g = group_of(nm)
            if g:
                caps = set(api_caps(g[0]))
                caps.discard(cap) if cap in caps else caps.add(cap)
                apis.update_many({"base_url": g[0]["base_url"], "model": g[0]["model"]},
                                 {"$set": {"caps": sorted(caps)}})
            send_provider_detail(chat_id, nm, message_id=mid)
        elif action == "def":
            nm, cap = arg.rsplit(":", 1)
            g = group_of(nm)
            set_cfg(f"default_{cap}", g[0]["name"] if g else nm)
            send_provider_detail(chat_id, nm, message_id=mid)
        elif action == "sysprompt":
            send_sysprompt(chat_id, message_id=mid)
        elif action == "syschange":
            clear_state(user_id)
            set_state(user_id, step="sysprompt")
            edit_or_send(chat_id,
                "✏️ Send the new system prompt:\n\n"
                "• As a direct text message, or\n"
                "• By attaching a .txt file\n\n"
                "/cancel to stop.",
                reply_markup={"inline_keyboard":[[{"text":"❌ Cancel","callback_data":"adm:sysprompt"}]]},
                message_id=mid)
        elif action == "sysreset":
            config.delete_one({"_id": "system_prompt"})
            _cfg_cache.pop("sysprompt", None)
            send_sysprompt(chat_id, message_id=mid)
        elif action == "imgsys":
            send_image_sysprompt(chat_id, message_id=mid)
        elif action == "imgsyschange":
            clear_state(user_id)
            set_state(user_id, step="imgsysprompt")
            edit_or_send(chat_id,
                "✏️ Send the image system prompt (style/instruction text "
                "prepended to every image prompt):\n\n"
                "Example: ultra detailed, cinematic lighting, sharp focus, "
                "no text or watermark in image\n\n/cancel to stop.",
                reply_markup={"inline_keyboard":[[{"text":"❌ Cancel","callback_data":"adm:imgsys"}]]},
                message_id=mid)
        elif action == "imgsysclear":
            set_cfg("image_system_prompt", "")
            send_image_sysprompt(chat_id, message_id=mid)
        elif action == "imgsysmain":
            set_cfg("image_use_main_prompt", not image_use_main_prompt())
            send_image_sysprompt(chat_id, message_id=mid)
        elif action == "imgsysenhance":
            set_cfg("image_auto_enhance", not image_auto_enhance_on())
            send_image_sysprompt(chat_id, message_id=mid)
        elif action == "imgsize":
            if arg in {k for k, _l, _s in IMAGE_SIZES}:
                set_cfg("image_size", arg)
            send_image_sysprompt(chat_id, message_id=mid)
        elif action == "imgwatermark":
            set_cfg("image_watermark", not image_watermark_on())
            send_image_sysprompt(chat_id, message_id=mid)
        elif action == "imgextend":
            set_cfg("image_prompt_extend", not image_prompt_extend_on())
            send_image_sysprompt(chat_id, message_id=mid)
        elif action == "imgchoose":
            send_img_choose_provider(chat_id, user_id, message_id=mid)
        elif action == "imgprov":
            send_img_choose_models(chat_id, user_id,
                int(arg) if arg.isdigit() else -1, message_id=mid)
        elif action == "imgmpage":
            send_img_choose_models(chat_id, user_id, None,
                page=int(arg) if arg.lstrip("-").isdigit() else 0,
                message_id=mid)
        elif action == "imgmodel":
            st = get_state(user_id)
            models = st.get("img_models") or []
            base = st.get("img_base")
            idx = int(arg) if arg.isdigit() else -1
            if not (0 <= idx < len(models)) or not base:
                edit_or_send(chat_id,
                    "❌ Session expired. Open Image Settings again.",
                    message_id=mid)
            else:
                set_default_image_model(base, models[idx])
                edit_or_send(chat_id,
                    f"✅ Default image model set:\n⭐ {_default_image_label()}\n\n"
                    "/create will use this model.",
                    reply_markup={"inline_keyboard": [
                        [{"text": "🎨 Choose another",
                          "callback_data": "adm:imgchoose"}],
                        [{"text": "⬅️ Image Settings",
                          "callback_data": "adm:imgsys"}]]},
                    message_id=mid)
        elif action == "imgauto":
            edit_or_send(chat_id, "🤖 Scanning providers for the best image model…",
                         message_id=mid)
            best = auto_choose_image_model()
            if best:
                edit_or_send(chat_id,
                    f"🤖 Auto-chosen image model:\n"
                    f"⭐ {best['provider']} / {best['model']}\n\n"
                    "/create will use this model.",
                    reply_markup={"inline_keyboard": [
                        [{"text": "🎨 Choose manually",
                          "callback_data": "adm:imgchoose"}],
                        [{"text": "⬅️ Image Settings",
                          "callback_data": "adm:imgsys"}]]},
                    message_id=mid)
            else:
                edit_or_send(chat_id,
                    "❌ No image model found on any ON provider.\n"
                    "Turn a provider ON or choose manually.",
                    reply_markup={"inline_keyboard": [
                        [{"text": "🎨 Choose manually",
                          "callback_data": "adm:imgchoose"}],
                        [{"text": "⬅️ Image Settings",
                          "callback_data": "adm:imgsys"}]]},
                    message_id=mid)
        elif action == "stats":
            edit_or_send(chat_id, stats_text(),
                          reply_markup={"inline_keyboard":[[{"text":"🔄 Refresh","callback_data":"adm:stats","style":"primary"},
                                                             {"text":"⬅️ Owner Panel","callback_data":"adm:panel"}]]},
                          message_id=mid)
        elif action == "cancel":
            clear_state(user_id)
            send_admin_panel(chat_id, message_id=mid)
        elif action in ("api", "prov"):
            send_provider_detail(chat_id, arg, message_id=mid)
        elif action == "vis":
            g = group_of(arg)
            if g:
                toggle_visible_model(g[0]["base_url"], g[0]["model"])
                send_provider_detail(chat_id, arg, message_id=mid)
        elif action == "vmodels":
            send_visible_models_screen(chat_id, user_id, arg, message_id=mid)
        elif action in ("mv", "mr"):
            st = get_state(user_id)
            models = st.get("vm_models") or []
            idx = int(arg) if arg.isdigit() else -1
            if not (0 <= idx < len(models)) or not st.get("vm_base"):
                edit_or_send(chat_id, "❌ Session expired. Open the provider again.",
                             message_id=mid)
            elif action == "mv":
                toggle_visible_model(st["vm_base"], models[idx])
                send_visible_models_screen(chat_id, user_id, st.get("vm_prov", ""),
                                           page=st.get("vm_page", 0), message_id=mid)
            else:
                set_state(user_id, step="model_rename", vm_model=models[idx])
                cur = next((e["display"] for e in visible_models()
                            if e["base"] == st["vm_base"]
                            and e["model"] == models[idx]), models[idx])
                edit_or_send(chat_id,
                    f"✏️ Display name for {models[idx]}\n"
                    f"Users currently see: {cur}\n\n"
                    "Send the new name (e.g. GPT-5 Turbo), "
                    "or send reset to show the real model name. /cancel to stop.",
                    reply_markup={"inline_keyboard": [[
                        {"text": "⬅️ Back",
                         "callback_data": f"adm:mpage:{st.get('vm_page', 0)}"}]]},
                    message_id=mid)
        elif action == "mpage":
            st = get_state(user_id)
            send_visible_models_screen(chat_id, user_id, st.get("vm_prov", ""),
                page=int(arg) if arg.lstrip("-").isdigit() else 0, message_id=mid)
        elif action == "mpurp":
            send_purpose_screen(chat_id, user_id,
                                int(arg) if arg.isdigit() else -1,
                                message_id=mid)
        elif action in ("mpset", "mpdef"):
            st = get_state(user_id)
            models = st.get("vm_models") or []
            base = st.get("vm_base")
            idx_s, _, purpose = arg.partition(":")
            idx = int(idx_s) if idx_s.isdigit() else -1
            if not (0 <= idx < len(models)) or not base:
                edit_or_send(chat_id, "❌ Session expired. Open the provider again.",
                             message_id=mid)
            else:
                model = models[idx]
                entries = visible_models()
                entry = next((e for e in entries if e["base"] == base
                              and e["model"] == model), None)
                if entry and action == "mpset" and purpose in PURPOSES:
                    entry["purpose"] = purpose
                    save_visible_models(entries)
                    if purpose != "image" and \
                            (cfg("default_image_model") or "") == f"{base}|{model}":
                        set_cfg("default_image_model", None)
                        set_cfg("default_image", None)
                elif entry and action == "mpdef":
                    entry["purpose"] = "image"
                    save_visible_models(entries)
                    set_cfg("default_image_model", f"{base}|{model}")
                    doc = apis.find_one({"base_url": base, "enabled": True}) \
                        or apis.find_one({"base_url": base})
                    if doc:
                        set_cfg("default_image", doc["name"])
                send_purpose_screen(chat_id, user_id, idx, message_id=mid)
        elif action == "vmadd":
            st = get_state(user_id)
            set_state(user_id, step="model_addmanual")
            edit_or_send(chat_id,
                "✍️ Send the exact model ID to add and show to users "
                "(it will use this provider's keys). /cancel to stop.",
                reply_markup={"inline_keyboard": [[
                    {"text": "⬅️ Back",
                     "callback_data": f"adm:mpage:{st.get('vm_page', 0)}"}]]},
                message_id=mid)
        elif action == "vmrefresh":
            st = get_state(user_id)
            send_visible_models_screen(chat_id, user_id, st.get("vm_prov", ""),
                                       message_id=mid, refetch=True)
        elif action == "addkey":
            g = group_of(arg)
            if g:
                clear_state(user_id)
                set_state(user_id, step="addkey", prov=g[0]["name"])
                edit_or_send(chat_id,
                    f"➕ Add key to {provider_name(g[0]['name'])} ({g[0]['model']})\n\n"
                    "Send the new API key. It will be tested before saving and "
                    "rotated automatically with the other keys.\n"
                    "🔒 Your key message will be deleted from chat. /cancel to stop.",
                    reply_markup={"inline_keyboard": [[
                        {"text": "⬅️ Back", "callback_data": f"adm:prov:{g[0]['name']}"}]]},
                    message_id=mid)
        elif action == "keytoggle":
            a = apis.find_one({"name": arg})
            if a:
                apis.update_one({"name": arg}, {"$set": {"enabled": not a["enabled"]}})
                send_provider_detail(chat_id, arg, message_id=mid)
        elif action == "keydel":
            g = group_of(arg)
            if len(g) <= 1:
                edit_or_send(chat_id,
                    "❌ This is the provider's only key. Delete the whole provider instead.",
                    reply_markup={"inline_keyboard": [[
                        {"text": "⬅️ Back", "callback_data": f"adm:prov:{arg}"}]]},
                    message_id=mid)
            else:
                a = next(x for x in g if x["name"] == arg)
                edit_or_send(chat_id,
                    f"🗑 Delete this {provider_name(arg)} key ({mask_key(a['api_key'])})? "
                    f"{len(g) - 1} keys will remain.",
                    reply_markup={"inline_keyboard": [[
                        {"text": "✅ Yes, delete", "callback_data": f"adm:keydelok:{arg}"},
                        {"text": "❌ No", "callback_data": f"adm:prov:{g[0]['name']}"}]]},
                    message_id=mid)
        elif action == "keydelok":
            g = group_of(arg)
            if len(g) > 1:
                apis.delete_one({"name": arg})
                send_provider_detail(chat_id, g[0]["name"] if g[0]["name"] != arg else g[1]["name"],
                                     message_id=mid)
            else:
                send_api_list(chat_id, message_id=mid)
        elif action == "test":
            g = group_of(arg)
            if g:
                a = next((x for x in g if x["enabled"]), g[0])
                edit_or_send(chat_id, f"🧪 Testing {provider_name(arg)} ({a['model']}, key {mask_key(a['api_key'])})…", message_id=mid)
                ok, detail = test_api(a["base_url"], a["api_key"], a["model"])
                edit_or_send(chat_id, f"{'✅ Test passed' if ok else '❌ Test failed'}: {provider_name(arg)}\n{detail}",
                             reply_markup={"inline_keyboard":[[{"text":"⬅️ Back","callback_data":f"adm:prov:{g[0]['name']}"}]]},
                             message_id=mid)
        elif action == "models":
            g = group_of(arg)
            if g:
                a = next((x for x in g if x["enabled"]), g[0])
                clear_state(user_id)
                set_state(user_id, step="model", mode="change", name=g[0]["name"],
                          prov=g[0]["name"], old_model=g[0]["model"],
                          base_url=a["base_url"], api_key=a["api_key"])
                edit_or_send(chat_id, f"🔍 Fetching models from {provider_name(arg)}…", message_id=mid)
                models, err = fetch_models(a["base_url"], a["api_key"])
                if models:
                    set_state(user_id, models=models, page=0)
                    send_model_picker(chat_id, user_id, 0, message_id=mid)
                else:
                    set_state(user_id, step="manual_model", models=[])
                    edit_or_send(chat_id, f"⚠️ Could not fetch models: {err}\n\nType the exact model name:", message_id=mid)
        elif action == "page":
            send_model_picker(chat_id, user_id,
                              int(arg) if arg.lstrip("-").isdigit() else 0,
                              message_id=mid)
        elif action == "model":
            st = get_state(user_id)
            models = st.get("models", [])
            idx = int(arg) if arg.isdigit() else -1
            if 0 <= idx < len(models):
                finish_model_choice(chat_id, user_id, models[idx], message_id=mid)
            else:
                edit_or_send(chat_id, "❌ Session expired. Start again from /admin", message_id=mid)
        elif action == "manualmodel":
            set_state(user_id, step="manual_model")
            edit_or_send(chat_id, "✍️ Type the exact model name, I will test it before saving:", message_id=mid)
        elif action == "provtoggle":
            g = group_of(arg)
            if g:
                turn_on = not any(x["enabled"] for x in g)
                apis.update_many({"base_url": g[0]["base_url"], "model": g[0]["model"]},
                                 {"$set": {"enabled": turn_on}})
            send_api_list(chat_id, message_id=mid)
        elif action == "toggle":
            g = group_of(arg)
            if g:
                turn_on = not any(x["enabled"] for x in g)
                apis.update_many({"base_url": g[0]["base_url"], "model": g[0]["model"]},
                                 {"$set": {"enabled": turn_on}})
                send_provider_detail(chat_id, arg, message_id=mid)
        elif action in ("up", "down"):
            groups = provider_groups()
            idx = next((i for i, g in enumerate(groups)
                        if any(x["name"] == arg for x in g)), None)
            j = idx - 1 if action == "up" else (idx + 1 if idx is not None else None)
            if idx is not None and j is not None and 0 <= j < len(groups):
                groups[idx], groups[j] = groups[j], groups[idx]
                prio = 0
                for g in groups:
                    for x in g:
                        prio += 1
                        apis.update_one({"name": x["name"]}, {"$set": {"priority": prio}})
            send_provider_detail(chat_id, arg, message_id=mid)
        elif action == "del":
            g = group_of(arg)
            edit_or_send(chat_id,
                 f"🗑 Delete provider {provider_name(arg)} with all {len(g)} keys? "
                 "This cannot be undone.",
                 reply_markup={"inline_keyboard": [[
                     {"text": "✅ Yes, delete", "callback_data": f"adm:delok:{arg}"},
                     {"text": "❌ No", "callback_data": f"adm:prov:{arg}"}]]}, message_id=mid)
        elif action == "delok":
            g = group_of(arg)
            if g:
                names = {x["name"] for x in g}
                apis.delete_many({"base_url": g[0]["base_url"], "model": g[0]["model"]})
                for c in CAPS:
                    if cfg(f"default_{c}") in names:
                        set_cfg(f"default_{c}", None)
                if (cfg("default_image_model") or "").startswith(
                        g[0]["base_url"] + "|"):
                    set_cfg("default_image_model", None)
                remaining = apis.count_documents({"base_url": g[0]["base_url"]})
                entries = [e for e in visible_models()
                           if not (e["base"] == g[0]["base_url"] and
                                   (remaining == 0 or e["model"] == g[0]["model"]))]
                save_visible_models(entries)
            send_api_list(chat_id, message_id=mid)

# ---------- 📢 Broadcast system ----------
# Owner panel -> Broadcast. Compose any message (text/photo/video/document/
# voice/animation/sticker/audio/video_note, or forward anything) -> preview +
# target/options -> confirm -> rate-limited send engine with progress, cancel,
# blocked-user tracking, scheduling and history. Channel/group posting uses
# the same flow (owner's tap in panel = his approval for that post).
broadcasts = db["broadcasts"]
IST = timezone(timedelta(hours=5, minutes=30))
_bc_run_lock = threading.Lock()
_bc_cancel = {}          # run_id -> threading.Event
_BC_CAPTURE_STEPS = ("bc_compose", "bc_buttons", "bc_schedule",
                     "bc_userid", "bc_edit")
_BC_TARGETS = {
    "all": "👥 All users", "active": "🟢 Active (7 days)",
    "members": "📢 Channel members", "nonmembers": "👤 Non-members",
    "specific": "🎯 Specific user", "channel": "📣 Post to channel",
    "groups": "👨‍👩‍👧 Groups",
}

def _bc_tg(method, **kw):
    """Telegram call for broadcast paths: never owner-alerts (a 403 from a
    blocked user is normal broadcast data, not an error to page about)."""
    try:
        return SESSION.post(f"{TG}/{method}", json=kw, timeout=30).json()
    except Exception as e:
        return {"ok": False, "error_code": 0, "description": scrub(e)}

def _bc_ist(ts):
    return datetime.fromtimestamp(ts, IST).strftime("%d %b %I:%M %p IST")

def parse_bc_buttons(text):
    """'Text | https://url' per line = one row; '||' separates buttons in a
    row. Returns (rows, error). rows = [[{text,url},...],...]"""
    rows = []
    for line in (text or "").strip().splitlines():
        line = line.strip()
        if not line:
            continue
        row = []
        for part in line.split("||"):
            if "|" not in part:
                return None, f"Missing '|' in: {part.strip()[:60]}"
            label, url = [x.strip() for x in part.rsplit("|", 1)]
            if not label or len(label) > 64:
                return None, "Button text must be 1-64 characters."
            if not re.match(r"^(https?://|tg://)\S+$", url):
                return None, f"Button URL must start with https:// : {url[:60]}"
            row.append({"text": label, "url": url})
        if len(row) > 4:
            return None, "Max 4 buttons per row."
        rows.append(row)
    if len(rows) > 8:
        return None, "Max 8 button rows."
    return rows, None

def parse_bc_schedule(text, now=None):
    """'30m' / '2h' / '1d' / '14:30' / 'tomorrow 9:00' / '25 Dec 14:30' /
    '2026-12-25 14:30' (IST) -> epoch seconds, or None if unparseable/past."""
    now = time.time() if now is None else now
    t = (text or "").strip().lower()
    m = re.fullmatch(r"(\d+)\s*(s|sec|m|min|h|hr|d|day)s?", t)
    if m:
        mult = {"s": 1, "sec": 1, "m": 60, "min": 60, "h": 3600,
                "hr": 3600, "d": 86400, "day": 86400}[m.group(2)]
        ts = now + int(m.group(1)) * mult
        return ts if ts > now + 20 else None
    base = datetime.fromtimestamp(now, IST)
    for fmt in ("%Y-%m-%d %H:%M", "%d %b %Y %H:%M", "%d %b %H:%M",
                "%d/%m %H:%M", "%H:%M"):
        s = t.replace("tomorrow", "").strip()
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=IST)
        except ValueError:
            continue
        if fmt == "%H:%M":
            dt = base.replace(hour=dt.hour, minute=dt.minute,
                              second=0, microsecond=0)
            if "tomorrow" in t or dt.timestamp() <= now:
                dt += timedelta(days=1)
        elif dt.year == 1900:  # no year given
            dt = dt.replace(year=base.year)
            if dt.timestamp() <= now:
                dt = dt.replace(year=base.year + 1)
        ts = dt.timestamp()
        return ts if ts > now + 20 else None
    if t.startswith("tomorrow"):
        dt = (base + timedelta(days=1)).replace(hour=9, minute=0,
                                                second=0, microsecond=0)
        return dt.timestamp()
    return None

def bc_draft(user_id=ADMIN_ID):
    return get_state(user_id).get("bc_draft") or None

def bc_save_draft(draft, step="bc_ready"):
    set_state(ADMIN_ID, step=step, bc_draft=draft)

def _bc_user_query():
    return {"banned": {"$ne": True}, "bc_blocked": {"$ne": True},
            "user_id": {"$ne": ADMIN_ID}}

def _bc_active_ids():
    cutoff = time.time() - 7 * 86400
    ids = {u["user_id"] for u in users.find(
        {**_bc_user_query(), "last_seen": {"$gte": cutoff}}, {"user_id": 1})}
    try:  # users from before last_seen tracking: recent history counts
        ids |= {i for i in history.distinct(
            "user_id", {"ts": {"$gte": cutoff}}) if isinstance(i, int)}
    except Exception:
        pass
    ids.discard(ADMIN_ID)
    bad = {u["user_id"] for u in users.find(
        {"$or": [{"banned": True}, {"bc_blocked": True}]}, {"user_id": 1})}
    return [i for i in ids if i not in bad]

def _bc_is_member(user_id):
    r = _bc_tg("getChatMember", chat_id=channel_name(), user_id=user_id)
    return (r.get("result") or {}).get("status") in (
        "member", "administrator", "creator")

def bc_resolve(draft):
    """(chat_id list, label) for the draft's target. Member checks hit the
    Telegram API per user - call from a worker thread, never inline UI."""
    target = draft.get("target", "all")
    if target == "channel":
        return [channel_name()], f"Channel {channel_name()}"
    if target == "groups":
        ids = [c["chat_id"] for c in allowed_chats.find(
            {"type": {"$in": ["group", "supergroup"]}})]
        return ids, f"{len(ids)} group(s)"
    if target == "specific":
        return [draft["target_id"]], f"User {draft['target_id']}"
    if target == "active":
        ids = _bc_active_ids()
        return ids, f"Active users ({len(ids)})"
    ids = [u["user_id"] for u in users.find(_bc_user_query(), {"user_id": 1})]
    if target in ("members", "nonmembers"):
        want = target == "members"
        ids = [i for i in ids if _bc_is_member(i) == want]
        return ids, f"{'Channel members' if want else 'Non-members'} ({len(ids)})"
    return ids, f"All users ({len(ids)})"

def bc_counts():
    try:
        return {
            "all": users.count_documents(_bc_user_query()),
            "active": len(_bc_active_ids()),
            "blocked": users.count_documents({"bc_blocked": True}),
            "groups": allowed_chats.count_documents(
                {"type": {"$in": ["group", "supergroup"]}}),
            "scheduled": broadcasts.count_documents({"status": "scheduled"}),
        }
    except Exception:
        return {"all": 0, "active": 0, "blocked": 0, "groups": 0,
                "scheduled": 0}

def _bc_markup(draft):
    rows = draft.get("buttons") or []
    if not rows or draft.get("forward"):
        return None
    return {"inline_keyboard": rows}

def bc_send_one(draft, chat_id):
    """Send draft to one chat. Returns (status, detail, message_id):
    status ok|blocked|failed. Retries 429 (retry_after) and network once."""
    kind = draft.get("kind", "text")
    markup = _bc_markup(draft)
    override = draft.get("override_text")
    common = {}
    if draft.get("silent"):
        common["disable_notification"] = True
    if draft.get("protect"):
        common["protect_content"] = True
    if draft.get("forward") and draft.get("src_msg"):
        method = "forwardMessage"
        kw = {"chat_id": chat_id, "from_chat_id": draft["src_chat"],
              "message_id": draft["src_msg"], **common}
    elif kind == "text" and (override is not None or markup
                             or not draft.get("src_msg")):
        method = "sendMessage"
        kw = {"chat_id": chat_id, **common}
        if override is not None:
            kw.update(text=md_to_html(override), parse_mode="HTML")
        else:
            kw["text"] = draft.get("text") or ""
            if draft.get("entities"):
                kw["entities"] = draft["entities"]
        if not draft.get("preview", True):
            kw["link_preview_options"] = {"is_disabled": True}
        if markup:
            kw["reply_markup"] = markup
    elif kind == "photo" and (override is not None or markup):
        method = "sendPhoto"
        kw = {"chat_id": chat_id, "photo": draft["file_id"], **common}
        if override is not None:
            kw.update(caption=md_to_html(override), parse_mode="HTML")
        elif draft.get("caption"):
            kw["caption"] = draft["caption"]
            if draft.get("caption_entities"):
                kw["caption_entities"] = draft["caption_entities"]
        if markup:
            kw["reply_markup"] = markup
    else:  # copyMessage: exact formatting/entities/media, no forward tag
        method = "copyMessage"
        kw = {"chat_id": chat_id, "from_chat_id": draft["src_chat"],
              "message_id": draft["src_msg"], **common}
        if override is not None and kind not in ("sticker", "video_note"):
            kw.update(caption=md_to_html(override), parse_mode="HTML")
        if kind == "text" and not draft.get("preview", True):
            kw["link_preview_options"] = {"is_disabled": True}
        if markup:
            kw["reply_markup"] = markup
    for attempt in range(4):
        r = _bc_tg(method, **kw)
        if r.get("ok"):
            return "ok", "", (r.get("result") or {}).get("message_id")
        code = r.get("error_code")
        desc = str(r.get("description", ""))
        if code == 429 and attempt < 3:
            wait = min(int((r.get("parameters") or {})
                           .get("retry_after", 3)), 60)
            time.sleep(wait + 0.5)
            continue
        if code == 0 and attempt < 1:  # network blip: one retry
            time.sleep(2)
            continue
        low = desc.lower()
        if code == 403 or "bot was blocked" in low or "user is deactivated" in low:
            return "blocked", desc, None
        if code == 400 and ("chat not found" in low or "user not found" in low
                            or "peer_id_invalid" in low):
            return "blocked", desc, None  # dead chat: skip in future too
        return "failed", f"{code}: {desc}"[:160], None
    return "failed", "429: rate limited after retries", None

def _bc_snippet(draft):
    s = (draft.get("override_text") or draft.get("text")
         or draft.get("caption") or draft.get("kind", "message"))
    return " ".join(str(s).split())[:80]

def _bc_prune_history():
    try:
        old = list(broadcasts.find(
            {"status": {"$in": ["done", "cancelled", "failed",
                                "interrupted"]}},
            {"_id": 1}).sort("created_at", -1).skip(20))
        if old:
            broadcasts.delete_many({"_id": {"$in": [d["_id"] for d in old]}})
    except Exception:
        pass

def _bc_run(draft, doc_id, run_id):
    """Sending engine. Caller holds _bc_run_lock; released here."""
    started = time.time()
    sent = blocked = failed = 0
    cancelled = False
    progress_id = None
    try:
        broadcasts.update_one({"_id": doc_id},
            {"$set": {"status": "running", "started_at": started}})
        ids, label = bc_resolve(draft)
        total = len(ids)
        r = send(ADMIN_ID,
                 f"🚀 Broadcast started\nTarget: {label}\n"
                 f"Message: {_bc_snippet(draft)}\nPreparing…",
                 reply_markup={"inline_keyboard": [[
                     {"text": "⏹ Cancel broadcast",
                      "callback_data": f"adm:bcstop:{run_id}",
                      "style": "danger"}]]})
        progress_id = ((r or {}).get("result") or {}).get("message_id")
        pin = draft.get("pin") and draft.get("target") in ("channel",
                                                           "groups")
        pace = 0.04  # ~25/sec, under Telegram's ~30/sec broadcast limit
        next_at = time.time()
        last_edit = 0
        for i, chat_id in enumerate(ids, 1):
            if _bc_cancel.get(run_id) and _bc_cancel[run_id].is_set():
                cancelled = True
                break
            status, detail, mid = bc_send_one(draft, chat_id)
            if status == "ok":
                sent += 1
                if pin and mid:
                    _bc_tg("pinChatMessage", chat_id=chat_id, message_id=mid,
                           disable_notification=bool(draft.get("silent")))
            elif status == "blocked":
                blocked += 1
                if isinstance(chat_id, int) and chat_id > 0:
                    users.update_one({"user_id": chat_id},
                        {"$set": {"bc_blocked": True,
                                  "bc_blocked_at": time.time()}})
            else:
                failed += 1
                print("broadcast fail", chat_id, scrub(detail))
            wait = next_at + pace - time.time()
            next_at = max(next_at + pace, time.time())
            if wait > 0:
                time.sleep(wait)
            if progress_id and (i % 50 == 0 or time.time() - last_edit >= 5) \
                    and i < total:
                last_edit = time.time()
                _bc_tg("editMessageText", chat_id=ADMIN_ID,
                       message_id=progress_id,
                       text=(f"🚀 Broadcasting… {i}/{total}\n"
                             f"✅ {sent}  🚫 {blocked}  ❌ {failed}"),
                       reply_markup={"inline_keyboard": [[
                           {"text": "⏹ Cancel broadcast",
                            "callback_data": f"adm:bcstop:{run_id}",
                            "style": "danger"}]]})
        dur = int(time.time() - started)
        status = "cancelled" if cancelled else "done"
        broadcasts.update_one({"_id": doc_id}, {"$set": {
            "status": status, "sent": sent, "blocked": blocked,
            "failed": failed, "total": total, "label": label,
            "finished_at": time.time(), "duration": dur}})
        report = (f"{'⏹ Broadcast cancelled' if cancelled else '📢 Broadcast complete'}\n\n"
                  f"Target: {label}\n"
                  f"✅ Delivered: {sent}\n🚫 Blocked/dead: {blocked}\n"
                  f"❌ Failed: {failed}\n👥 Total: {total}\n"
                  f"⏱ Duration: {dur // 60}m {dur % 60}s")
        if progress_id:
            _bc_tg("editMessageText", chat_id=ADMIN_ID,
                   message_id=progress_id, text=report)
        else:
            send(ADMIN_ID, report)
    except Exception as e:
        print("broadcast run crashed:", scrub(traceback.format_exc()[-600:]))
        try:
            broadcasts.update_one({"_id": doc_id},
                {"$set": {"status": "failed", "error": scrub(e),
                          "sent": sent, "blocked": blocked, "failed": failed,
                          "finished_at": time.time()}})
        except Exception:
            pass
        owner_alert("Broadcast engine", e)
    finally:
        _bc_cancel.pop(run_id, None)
        _bc_prune_history()
        _bc_run_lock.release()

def bc_start(draft, doc_id=None):
    """Start sending now in a thread. False if another broadcast is running."""
    if not _bc_run_lock.acquire(blocking=False):
        return False
    try:
        if doc_id is None:
            doc_id = broadcasts.insert_one({
                "draft": draft, "target": draft.get("target", "all"),
                "snippet": _bc_snippet(draft), "status": "running",
                "created_at": time.time()}).inserted_id
        run_id = f"{int(time.time()) % 100000:05d}{sent_nonce()}"
        _bc_cancel[run_id] = threading.Event()
        threading.Thread(target=_bc_run, args=(draft, doc_id, run_id),
                         daemon=True).start()
        return True
    except Exception:
        _bc_run_lock.release()
        raise

def sent_nonce():
    return f"{int(time.time() * 1000) % 1000:03d}"

def bc_scheduler():
    """Fire due scheduled broadcasts; mark stale 'running' docs interrupted
    (bot restarted mid-send in a previous process)."""
    while True:
        try:
            broadcasts.update_many(
                {"status": "running",
                 "started_at": {"$lt": time.time() - 1800}},
                {"$set": {"status": "interrupted",
                          "finished_at": time.time()}})
            doc = broadcasts.find_one(
                {"status": "scheduled", "run_at": {"$lte": time.time()}},
                sort=[("run_at", 1)])
            if doc and bc_start(doc["draft"], doc_id=doc["_id"]):
                pass  # running in its thread; loop re-checks in 30s
        except Exception as e:
            print("bc scheduler:", scrub(e))
        time.sleep(30)

# ---- Broadcast UI ----
def send_bc_panel(chat_id, message_id=None):
    c = bc_counts()
    rows = [[{"text": "✍️ New Broadcast", "callback_data": "adm:bcnew",
              "style": "success"}]]
    if bc_draft():
        rows.append([{"text": "📝 Continue draft",
                      "callback_data": "adm:bccontrols", "style": "primary"}])
    rows.append([{"text": f"🕐 Scheduled ({c['scheduled']})",
                  "callback_data": "adm:bcschedlist", "style": "primary"},
                 {"text": "🗂 History", "callback_data": "adm:bchistory",
                  "style": "primary"}])
    rows.append([{"text": "⬅️ Owner Panel", "callback_data": "adm:panel"}])
    edit_or_send(chat_id,
        f"📢 Broadcast\n\n"
        f"👥 Users: {c['all']}  •  🟢 Active 7d: {c['active']}\n"
        f"🚫 Blocked/dead (skipped): {c['blocked']}  •  "
        f"👨‍👩‍👧 Groups: {c['groups']}\n"
        f"📣 Channel: {channel_name()}\n\n"
        "Send text, photo, video, file, voice, sticker — or forward any "
        "message — and broadcast it to users, groups, or post it to the "
        "channel. Buttons, pin, silent, scheduling supported.",
        reply_markup={"inline_keyboard": rows}, message_id=message_id)

def _bc_summary(draft):
    target = draft.get("target", "all")
    tlabel = _BC_TARGETS.get(target, target)
    if target == "specific":
        tlabel += f" ({draft.get('target_id')})"
    if target == "channel":
        tlabel += f" {channel_name()}"
    opts = []
    opts.append("↪️ Forward tag" if draft.get("forward") else "📋 Copy (no tag)")
    if draft.get("silent"):
        opts.append("🔕 Silent")
    if draft.get("pin"):
        opts.append("📌 Pin")
    if draft.get("protect"):
        opts.append("🔒 Protected")
    if not draft.get("preview", True):
        opts.append("🚫 Link preview")
    nbtn = sum(len(r) for r in draft.get("buttons") or [])
    if nbtn:
        opts.append(f"🔘 {nbtn} button(s)")
    return (f"📝 Draft: {draft.get('kind', 'text')} — {_bc_snippet(draft)}\n"
            f"🎯 Target: {tlabel}\n⚙️ {' • '.join(opts)}")

def bc_controls(chat_id, message_id=None):
    draft = bc_draft()
    if not draft:
        return send_bc_panel(chat_id, message_id=message_id)
    c = bc_counts()
    cur = draft.get("target", "all")
    def tbtn(key, label):
        return {"text": ("✅ " if cur == key else "") + label,
                "callback_data": f"adm:bctarget:{key}",
                "style": "success" if cur == key else "primary"}
    def obtn(key, label):
        on = bool(draft.get(key))
        return {"text": f"{'✅' if on else '⬜'} {label}",
                "callback_data": f"adm:bcopt:{key}"}
    rows = [
        [tbtn("all", f"👥 All ({c['all']})"),
         tbtn("active", f"🟢 Active 7d ({c['active']})")],
        [tbtn("members", "📢 Members"), tbtn("nonmembers", "👤 Non-members")],
        [tbtn("specific", "🎯 Specific user"),
         tbtn("groups", f"👨‍👩‍👧 Groups ({c['groups']})")],
        [tbtn("channel", f"📣 Post to {channel_name()}")],
        [obtn("forward", "Forward tag"), obtn("silent", "Silent 🔕")],
        [obtn("pin", "Pin 📌"), obtn("protect", "Protect 🔒")],
        [{"text": "🔘 Buttons", "callback_data": "adm:bcbuttons"},
         {"text": "✏️ Edit text", "callback_data": "adm:bcedit"}],
        [{"text": "🧪 Send test to me", "callback_data": "adm:bctest",
          "style": "primary"}],
        [{"text": "🚀 Send now", "callback_data": "adm:bcsend",
          "style": "success"},
         {"text": "🕐 Schedule", "callback_data": "adm:bcsched",
          "style": "primary"}],
        [{"text": "❌ Discard draft", "callback_data": "adm:bcdiscard",
          "style": "danger"},
         {"text": "⬅️ Broadcast", "callback_data": "adm:bc"}],
    ]
    edit_or_send(chat_id,
        _bc_summary(draft) +
        "\n\nPin works for channel/groups. Buttons need Copy mode "
        "(forward tag off). Member counts are checked on the confirm screen.",
        reply_markup={"inline_keyboard": rows}, message_id=message_id)

def bc_confirm(chat_id, message_id=None):
    draft = bc_draft()
    if not draft:
        return send_bc_panel(chat_id, message_id=message_id)
    edit_or_send(chat_id, "🔍 Counting recipients…", message_id=message_id)
    ids, label = bc_resolve(draft)
    warn = ""
    if draft.get("target") == "channel":
        warn = f"\n\n⚠️ This will POST to {channel_name()} publicly."
    if not ids:
        return edit_or_send(chat_id,
            f"❌ No recipients for {label}. Nothing to send.",
            reply_markup={"inline_keyboard": [[
                {"text": "⬅️ Back", "callback_data": "adm:bccontrols"}]]},
            message_id=message_id)
    edit_or_send(chat_id,
        f"🚀 Confirm broadcast\n\n{_bc_summary(draft)}\n"
        f"👥 Recipients: {len(ids)} ({label}){warn}\n\n"
        "Blocked/banned users are skipped automatically.",
        reply_markup={"inline_keyboard": [
            [{"text": f"✅ Yes, send to {len(ids)}",
              "callback_data": "adm:bcsendok", "style": "success"}],
            [{"text": "⬅️ Back", "callback_data": "adm:bccontrols"}]]},
        message_id=message_id)

def bc_scheduled_list(chat_id, message_id=None):
    docs = list(broadcasts.find({"status": "scheduled"})
                .sort("run_at", 1).limit(10))
    rows = [[{"text": f"❌ {_bc_ist(d['run_at'])} — {d.get('snippet','')[:32]}",
              "callback_data": f"adm:bcschedcancel:{d['_id']}",
              "style": "danger"}] for d in docs]
    rows.append([{"text": "⬅️ Broadcast", "callback_data": "adm:bc"}])
    lines = ["🕐 Scheduled broadcasts\n"]
    for d in docs:
        lines.append(f"• {_bc_ist(d['run_at'])} → "
                     f"{_BC_TARGETS.get(d.get('target'), d.get('target'))}: "
                     f"{d.get('snippet', '')}")
    if not docs:
        lines.append("None scheduled.")
    else:
        lines.append("\nTap one to cancel it.")
    edit_or_send(chat_id, "\n".join(lines),
                 reply_markup={"inline_keyboard": rows},
                 message_id=message_id)

def bc_history(chat_id, message_id=None):
    docs = list(broadcasts.find(
        {"status": {"$in": ["done", "cancelled", "failed", "interrupted",
                            "running"]}}).sort("created_at", -1).limit(10))
    lines = ["🗂 Broadcast history (last 10)\n"]
    for d in docs:
        when = _bc_ist(d.get("finished_at") or d.get("created_at")
                       or time.time())
        lines.append(
            f"• {when} [{d.get('status')}] {d.get('label') or d.get('target')}\n"
            f"  ✅{d.get('sent', 0)} 🚫{d.get('blocked', 0)} "
            f"❌{d.get('failed', 0)} — {d.get('snippet', '')[:50]}")
    if not docs:
        lines.append("No broadcasts yet.")
    edit_or_send(chat_id, "\n".join(lines),
        reply_markup={"inline_keyboard": [[
            {"text": "⬅️ Broadcast", "callback_data": "adm:bc"}]]},
        message_id=message_id)

def handle_bc_message(msg):
    """Owner message while a broadcast step is active. True = consumed."""
    chat_id = msg["chat"]["id"]
    text = (msg.get("text") or "").strip()
    st = get_state(ADMIN_ID)
    step = st.get("step")
    if step not in _BC_CAPTURE_STEPS:
        return False
    if text.lower() in ("/cancel", "cancel"):
        clear_state(ADMIN_ID)
        send(chat_id, "❌ Broadcast cancelled.")
        send_bc_panel(chat_id)
        return True
    draft = st.get("bc_draft") or {}
    if step == "bc_compose":
        if msg.get("media_group_id"):
            send(chat_id, "⚠️ Albums are not supported for broadcast — "
                          "send a single photo/video/file instead.")
            return True
        kind, file_id = "other", None
        for k in ("photo", "video", "animation", "document", "voice",
                  "audio", "sticker", "video_note"):
            if msg.get(k):
                kind = k
                file_id = (msg[k][-1]["file_id"] if k == "photo"
                           else msg[k]["file_id"])
                break
        if kind == "other" and msg.get("text"):
            kind = "text"
        draft = {
            "src_chat": chat_id, "src_msg": msg["message_id"],
            "kind": kind, "file_id": file_id,
            "text": msg.get("text"), "entities": msg.get("entities"),
            "caption": msg.get("caption"),
            "caption_entities": msg.get("caption_entities"),
            "target": draft.get("target", "all"),
            "target_id": draft.get("target_id"),
            "forward": False, "silent": False, "pin": False,
            "protect": False, "preview": True, "buttons": [],
            "override_text": None,
        }
        bc_save_draft(draft)
        status, detail, _ = bc_send_one(draft, ADMIN_ID)
        send(chat_id, "👆 Preview (exactly as recipients will see it)"
             if status == "ok" else
             f"⚠️ Preview failed: {detail}\nDraft saved anyway — check options.")
        bc_controls(chat_id)
        return True
    if step == "bc_buttons":
        if text.lower() == "clear":
            draft["buttons"] = []
        else:
            rows, err = parse_bc_buttons(text)
            if err:
                send(chat_id, f"❌ {err}\nFormat per line: Text | https://url\n"
                              "Same row: Text | url || Text2 | url2\n"
                              "Send again or /cancel:")
                return True
            draft["buttons"] = rows
            if rows:
                draft["forward"] = False  # buttons need copy/send, not forward
        bc_save_draft(draft)
        send(chat_id, f"🔘 Buttons set: "
                      f"{sum(len(r) for r in draft['buttons'])}")
        bc_controls(chat_id)
        return True
    if step == "bc_edit":
        draft["override_text"] = None if text.lower() == "reset" else text
        bc_save_draft(draft)
        send(chat_id, "✏️ Text updated." if draft["override_text"]
             else "✏️ Original text restored.")
        bc_controls(chat_id)
        return True
    if step == "bc_userid":
        if not re.fullmatch(r"-?\d{5,}", text):
            send(chat_id, "❌ Send a numeric user ID only, or /cancel:")
            return True
        draft["target"] = "specific"
        draft["target_id"] = int(text)
        bc_save_draft(draft)
        u = users.find_one({"user_id": int(text)}) or {}
        send(chat_id, f"🎯 Target user: {text}"
                      + (f" ({u.get('name','')} @{u.get('username','')})"
                         if u else " (not in bot users yet)"))
        bc_controls(chat_id)
        return True
    if step == "bc_schedule":
        ts = parse_bc_schedule(text)
        if not ts:
            send(chat_id, "❌ Could not understand that time. Examples:\n"
                          "30m • 2h • 1d • 14:30 • tomorrow 9:00 • "
                          "25 Dec 14:30\nSend again or /cancel:")
            return True
        doc_id = broadcasts.insert_one({
            "draft": draft, "target": draft.get("target", "all"),
            "snippet": _bc_snippet(draft), "status": "scheduled",
            "run_at": ts, "created_at": time.time()}).inserted_id
        clear_state(ADMIN_ID)
        send(chat_id,
             f"🕐 Scheduled for {_bc_ist(ts)}\n{_bc_summary(draft)}",
             reply_markup={"inline_keyboard": [[
                 {"text": "❌ Cancel schedule",
                  "callback_data": f"adm:bcschedcancel:{doc_id}",
                  "style": "danger"}],
                 [{"text": "⬅️ Broadcast", "callback_data": "adm:bc"}]]})
        return True
    return False

def handle_bc_callback(action, arg, chat_id, mid):
    draft = bc_draft()
    if action == "bc":
        return send_bc_panel(chat_id, message_id=mid)
    if action == "bcnew":
        set_state(ADMIN_ID, step="bc_compose",
                  bc_draft={"target": "all"})
        return edit_or_send(chat_id,
            "✍️ New Broadcast\n\nSend the message to broadcast — text, "
            "photo, video, file, voice, sticker — or forward any message "
            "here. Formatting is preserved.\n\n/cancel to stop.",
            reply_markup={"inline_keyboard": [[
                {"text": "❌ Cancel", "callback_data": "adm:bc"}]]},
            message_id=mid)
    if action == "bccontrols":
        return bc_controls(chat_id, message_id=mid)
    if action == "bcschedlist":
        return bc_scheduled_list(chat_id, message_id=mid)
    if action == "bchistory":
        return bc_history(chat_id, message_id=mid)
    if action == "bcschedcancel":
        from bson import ObjectId
        try:
            r = broadcasts.update_one(
                {"_id": ObjectId(arg), "status": "scheduled"},
                {"$set": {"status": "cancelled",
                          "finished_at": time.time()}})
            msg = ("❌ Scheduled broadcast cancelled." if r.modified_count
                   else "⚠️ Already sent or cancelled.")
        except Exception:
            msg = "❌ Invalid schedule id."
        edit_or_send(chat_id, msg, message_id=mid)
        return bc_scheduled_list(chat_id)
    if action == "bcstop":
        ev = _bc_cancel.get(arg)
        if ev:
            ev.set()
            send(chat_id, "⏹ Cancelling broadcast after current message…")
        else:
            send(chat_id, "⚠️ That broadcast is not running anymore.")
        return
    if not draft or not draft.get("kind"):
        return send_bc_panel(chat_id, message_id=mid)
    if action == "bctarget":
        if arg == "specific":
            bc_save_draft(draft, step="bc_userid")
            return edit_or_send(chat_id,
                "🎯 Send the numeric user ID to broadcast to:\n/cancel to stop.",
                reply_markup={"inline_keyboard": [[
                    {"text": "⬅️ Back", "callback_data": "adm:bccontrols"}]]},
                message_id=mid)
        draft["target"] = arg
        bc_save_draft(draft)
        return bc_controls(chat_id, message_id=mid)
    if action == "bcopt":
        if arg == "forward":
            draft["forward"] = not draft.get("forward")
            if draft["forward"] and draft.get("buttons"):
                draft["buttons"] = []  # forwards cannot carry buttons
        elif arg in ("silent", "pin", "protect"):
            draft[arg] = not draft.get(arg)
        bc_save_draft(draft)
        return bc_controls(chat_id, message_id=mid)
    if action == "bcbuttons":
        bc_save_draft(draft, step="bc_buttons")
        cur = draft.get("buttons") or []
        cur_txt = "\n".join(" || ".join(f"{b['text']} | {b['url']}"
                                        for b in row) for row in cur)
        return edit_or_send(chat_id,
            "🔘 Send buttons, one row per line:\n\n"
            "Join Channel | https://t.me/rkgamersbgmi\n"
            "Open Bot | https://t.me/aihackurbot || Help | https://example.com\n\n"
            + (f"Current:\n{cur_txt}\n\n" if cur_txt else "")
            + "Send clear to remove all buttons. /cancel to stop.",
            reply_markup={"inline_keyboard": [[
                {"text": "⬅️ Back", "callback_data": "adm:bccontrols"}]]},
            message_id=mid)
    if action == "bcedit":
        bc_save_draft(draft, step="bc_edit")
        return edit_or_send(chat_id,
            "✏️ Send the new text/caption (Markdown **bold**, links ok).\n"
            "Send reset to restore the original. /cancel to stop.",
            reply_markup={"inline_keyboard": [[
                {"text": "⬅️ Back", "callback_data": "adm:bccontrols"}]]},
            message_id=mid)
    if action == "bctest":
        status, detail, _ = bc_send_one(draft, ADMIN_ID)
        send(chat_id, "🧪 Test sent above 👆" if status == "ok"
             else f"❌ Test failed: {detail}")
        return bc_controls(chat_id)
    if action == "bcsend":
        return bc_confirm(chat_id, message_id=mid)
    if action == "bcsendok":
        if bc_start(draft):
            clear_state(ADMIN_ID)
            return edit_or_send(chat_id,
                "🚀 Broadcast started — progress updates coming in this chat.",
                reply_markup={"inline_keyboard": [[
                    {"text": "📢 Broadcast", "callback_data": "adm:bc"}]]},
                message_id=mid)
        return edit_or_send(chat_id,
            "⚠️ Another broadcast is already running. Wait for it to finish "
            "or cancel it, then send again.",
            reply_markup={"inline_keyboard": [[
                {"text": "⬅️ Back", "callback_data": "adm:bccontrols"}]]},
            message_id=mid)
    if action == "bcsched":
        bc_save_draft(draft, step="bc_schedule")
        return edit_or_send(chat_id,
            "🕐 When should it send? (IST)\n\n"
            "Examples: 30m • 2h • 1d • 14:30 • tomorrow 9:00 • 25 Dec 14:30\n"
            "/cancel to stop.",
            reply_markup={"inline_keyboard": [[
                {"text": "⬅️ Back", "callback_data": "adm:bccontrols"}]]},
            message_id=mid)
    if action == "bcdiscard":
        clear_state(ADMIN_ID)
        return send_bc_panel(chat_id, message_id=mid)


def handle_guest(msg):
    """Bot API 10.0 guest mode: reply in chats bot is not a member of."""
    text = re.sub(r"@aihackurbot", "", msg.get("text") or "", flags=re.I).strip()
    gid = msg.get("guest_query_id")
    user_id = msg.get("from", {}).get("id")
    if not text or not gid:
        return
    if user_id != ADMIN_ID:
        u = users.find_one({"user_id": user_id}) or {}
        if u.get("banned") or cfg("maintenance", False):
            return
        if u.get("prompt_count", 0) >= free_limit() and not unlimited(user_id):
            text = None
            reply = f"🔒 Free limit over. Join {channel_name()} and chat unlimited with @aihackurbot"
            tg("answerGuestQuery", guest_query_id=gid, result={
                "type": "article", "id": "1", "title": "🔒 Join channel",
                "input_message_content": {"message_text": reply}})
            return
        count_prompt(user_id)
    reply = ai_reply(user_id, text, store=False)
    tg("answerGuestQuery", guest_query_id=gid, result={
        "type": "article", "id": "1", "title": "🤖 Uncensored AI",
        "description": reply[:100],
        "input_message_content": {"message_text": md_to_html(reply[:3900]), "parse_mode": "HTML"},
        "reply_markup": {"inline_keyboard": [[
            {"text": "💬 Chat with bot", "url": "https://t.me/aihackurbot", "style": "primary"}]]}})

def handle_inline(q):
    text = (q.get("query") or "").strip()
    if len(text) < 10 or not text.endswith("?"):
        return  # only answer complete questions, not every keystroke
    user_id = q.get("from", {}).get("id")
    if user_id != ADMIN_ID:
        u = users.find_one({"user_id": user_id}) or {}
        if u.get("banned") or cfg("maintenance", False):
            return
        if u.get("prompt_count", 0) >= free_limit() and not unlimited(user_id):
            tg("answerInlineQuery", inline_query_id=q["id"], cache_time=0, results=[{
                "type": "article", "id": "join", "title": "🔒 Join channel for unlimited chat",
                "description": channel_name(),
                "input_message_content": {"message_text": f"Join {channel_name()} and chat with @aihackurbot"}}])
            return
        count_prompt(user_id)
    reply = ai_reply(user_id, text, store=False)
    tg("answerInlineQuery", inline_query_id=q["id"], cache_time=0, results=[{
        "type": "article", "id": "1", "title": "🤖 AI Reply",
        "description": reply[:100],
        "input_message_content": {"message_text": md_to_html(reply[:3900]), "parse_mode": "HTML"}}])

# ---------- 1-hour user media/file auto-delete ----------
# Owner rule: user photos/files/media must not stay in MongoDB >1 hour.
# What this deletes (older than MEDIA_RETENTION_SECS):
#   * history entries flagged media=True (photo/video/album/sticker/
#     image-create/edit/file uploads) + legacy media placeholders
#     ([photo]/[video]/[album]/[sticker]/[image...]/[file: ...]/
#     [generated image]) from before the flag existed
#   * any media payload fields (file_id/media_url/data/base64) or
#     base64 data-URL content that ever landed in history (defensive:
#     current code stores only text placeholders, never file bytes)
#   * users.last_prompt once the user has been idle >1h
#   * non-owner admin_state flow docs idle >1h (may hold a BYOK key
#     mid-entry; saved BYOK in user_apis is NOT touched)
# What stays: text chat history, user accounts/settings/language/
# prompt counts/bans, user_apis (BYOK), apis, config/system prompt,
# allowed_chats, usage stats (own 30d TTL), and ALL owner data
# (broadcast drafts/scheduled/history, owner state). No TTL index on
# history.ts: that would delete text history too, which owner did
# not ask for - the thread below is the precise mechanism.
_MEDIA_PLACEHOLDER = re.compile(
    r"^\[(photo|video|album|sticker|image|generated image)\b"
    r"|\[file: [^\]]*\]\s*$")
_MEDIA_FIELDS = ("file_id", "media_url", "data", "base64", "file_path")

def media_cleanup_once(now=None):
    """One purge pass. Returns counts dict (for logs/tests)."""
    cutoff = (now or time.time()) - MEDIA_RETENTION_SECS
    counts = {}
    # flagged + legacy-placeholder media/file history entries
    counts["history_media"] = history.delete_many({
        "ts": {"$lt": cutoff},
        "$or": [{"media": True},
                {"content": {"$regex": _MEDIA_PLACEHOLDER.pattern}}],
    }).deleted_count
    # defensive: strip media payload fields from remaining old docs
    counts["history_fields"] = history.update_many(
        {"ts": {"$lt": cutoff},
         "$or": [{f: {"$exists": True}} for f in _MEDIA_FIELDS]},
        {"$unset": {f: "" for f in _MEDIA_FIELDS}}).modified_count
    # defensive: base64 data-URL content in old docs -> placeholder
    n = 0
    for doc in history.find(
            {"ts": {"$lt": cutoff},
             "content": {"$regex": "data:[^;,]+;base64,"}},
            {"_id": 1}).limit(500):
        history.update_one({"_id": doc["_id"]},
            {"$set": {"content": "[media deleted after 1 hour]"}})
        n += 1
    counts["history_base64"] = n
    # idle users: forget last prompt text (account/settings stay)
    counts["last_prompt"] = users.update_many(
        {"last_seen": {"$lt": cutoff}, "last_prompt": {"$exists": True}},
        {"$unset": {"last_prompt": ""}}).modified_count
    # stale non-owner flow state; owner state (broadcast drafts) kept
    counts["flow_state"] = admin_state.delete_many(
        {"_id": {"$ne": ADMIN_ID},
         "updated_at": {"$lt": cutoff}}).deleted_count
    return counts

def media_cleanup_loop():
    while True:
        try:
            counts = media_cleanup_once()
            if any(counts.values()):
                print("media cleanup:", counts)
        except Exception as e:
            print("media cleanup error:", scrub(e))
        time.sleep(600)  # every 10 minutes

def health_server():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"OK v-sysprompt-log")
        def log_message(self, *a): pass
    HTTPServer(("0.0.0.0", int(os.environ.get("PORT", "10000"))), H).serve_forever()

def safe_run(fn, arg, where):
    """Thread wrapper: an exception must never silently kill a user request."""
    try:
        fn(arg)
    except Exception as e:
        print(f"{where} crashed:", scrub(traceback.format_exc()[-800:]))
        owner_alert(where, f"{type(e).__name__}: {e}", throttle_key=f"crash|{where}")
        try:
            chat_id = None
            if isinstance(arg, dict):
                chat_id = ((arg.get("message") or arg).get("chat") or {}).get("id")
            if chat_id:
                send(chat_id, "⚠️ Something went wrong, please try again.")
        except Exception:
            pass  # even the apology failing must not crash anything

# ---------- polling-loop transient disconnect handling ----------
# Telegram / the network routinely drops the long-poll connection
# ("Connection aborted / RemoteDisconnected", read timeouts, chunked
# encoding errors). Those are NOT owner-alert material: log only, back
# off exponentially, recreate SESSION if they repeat, and alert the
# owner only if polling has been failing continuously for >5 minutes
# (then at most once per 30 min while it stays down).
_POLL_TRANSIENT_TYPES = (
    requests.exceptions.ConnectionError,       # incl. ConnectTimeout, SSLError
    requests.exceptions.ReadTimeout,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.JSONDecodeError,      # non-JSON error page from TG edge
)
_POLL_TRANSIENT_NAMES = {
    "RemoteDisconnected", "ConnectionResetError", "BrokenPipeError",
    "ProtocolError", "NewConnectionError", "MaxRetryError",
    "ConnectTimeoutError", "ReadTimeoutError",
}

def _is_poll_transient(e):
    if isinstance(e, _POLL_TRANSIENT_TYPES):
        return True
    # urllib3 errors often arrive wrapped as cause/context/args of a
    # generic exception; walk the chain (bounded, cycle-safe).
    seen, stack = set(), [e]
    while stack and len(seen) < 20:
        cur = stack.pop()
        if id(cur) in seen or not isinstance(cur, BaseException):
            continue
        seen.add(id(cur))
        if type(cur).__name__ in _POLL_TRANSIENT_NAMES:
            return True
        stack.extend(a for a in (cur.__cause__, cur.__context__)
                     if isinstance(a, BaseException))
        stack.extend(a for a in cur.args if isinstance(a, BaseException))
    text = str(e)
    return "RemoteDisconnected" in text or "Connection aborted" in text

def _poll_backoff(consecutive):
    """1, 2, 4, 8, 16, then capped at 30s."""
    return min(30, 2 ** max(0, consecutive - 1))

def _poll_transient_failure(state, now):
    """Record one transient polling failure in state {since,count,
    last_alert}; returns (elapsed_secs, backoff_secs, recreate_session,
    alert_owner). Alert only after >5 min continuous failure, then
    throttled to once per 30 min."""
    if state.get("since") is None:
        state.update(since=now, count=0, last_alert=None)
    state["count"] += 1
    elapsed = now - state["since"]
    alert = (elapsed > 300
             and (state["last_alert"] is None
                  or now - state["last_alert"] >= 1800))
    if alert:
        state["last_alert"] = now
    return (elapsed, _poll_backoff(state["count"]),
            state["count"] % 3 == 0, alert)

def _poll_success(state):
    """Reset failure tracking after a good poll; returns
    (failures, down_secs) of the outage that just ended, or (0, 0)."""
    if not state.get("count"):
        state.update(since=None, count=0, last_alert=None)
        return 0, 0
    failures, since = state["count"], state["since"]
    state.update(since=None, count=0, last_alert=None)
    return failures, time.time() - since

def main():
    for coll, keys, uniq in ((history, [("user_id", 1), ("ts", 1)], False),
                             (users, [("user_id", 1)], True),
                             (apis, [("name", 1)], True),
                             (user_apis, [("user_id", 1), ("name", 1)], True),
                             (allowed_chats, [("chat_id", 1)], True),
                             (usage, [("ts", 1)], False),
                             (broadcasts, [("status", 1), ("run_at", 1)], False),
                             (history, [("ts", 1)], False)):
        try:
            coll.create_index(keys, unique=uniq)
        except Exception as e:
            print("index skip", coll.name, scrub(e))
            owner_alert(f"Mongo index {coll.name}", e, throttle_key=f"index|{coll.name}")
    try:  # usage auto-expires after 30 days
        usage.create_index("ts_dt", expireAfterSeconds=30 * 86400)
    except Exception as e:
        print("usage TTL index skip", scrub(e))
    threading.Thread(target=health_server, daemon=True).start()
    threading.Thread(target=bc_scheduler, daemon=True).start()
    threading.Thread(target=media_cleanup_loop, daemon=True).start()
    tg("setMyCommands", commands=[
        {"command": "start", "description": "Start / main menu"},
        {"command": "settings", "description": "Language settings"},
        {"command": "stop", "description": "Stop"},
        {"command": "reset", "description": "Clear chat history"},
        {"command": "me", "description": "My profile"},
        {"command": "export", "description": "Download chat history"},
        {"command": "help", "description": "Help"},
        {"command": "create", "description": "Create image"},
    ])
    tg("setMyDescription", description="Uncensored AI")
    tg("setMyShortDescription", short_description="Uncensored AI")
    tg("setChatMenuButton", menu_button={"type": "commands"})
    # NOTE: Bot API has no setMySettings method. Inline mode, inline
    # placeholder and guest mode are BotFather toggles (/setinline,
    # /setinlinefeedback etc.), not settable via API - do not re-add.
    print("Bot started")
    try:  # once per boot; owner_alert itself never raises
        ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
        SESSION.post(f"{TG}/sendMessage", json={"chat_id": ADMIN_ID,
            "text": f"🟢 Bot started\nTime: {ist:%d %b %H:%M:%S} IST"}, timeout=15)
    except Exception as e:
        print("startup alert failed:", scrub(e))
    offset = None
    poll_state = {"since": None, "count": 0, "last_alert": None}
    while True:
        try:
            resp = SESSION.get(f"{TG}/getUpdates",
                             params={"timeout": 50, "offset": offset,
                                     "allowed_updates": '["message","callback_query","my_chat_member","inline_query","guest_message","stopped_message_generation"]'},
                             timeout=60)
            if resp.status_code == 429 or resp.status_code >= 500:
                # TG edge overloaded/down: same transient handling as a
                # dropped connection, not an owner alert.
                raise requests.exceptions.ConnectionError(
                    f"Telegram getUpdates HTTP {resp.status_code}")
            r = resp.json()
            if not r.get("ok"):
                raise RuntimeError(
                    f"getUpdates not ok: {r.get('error_code')} "
                    f"{r.get('description')}")
            failures, down_secs = _poll_success(poll_state)
            if failures:
                print(f"Polling recovered after {failures} transient "
                      f"failure(s), down {down_secs:.0f}s")
            for upd in r.get("result", []):
                offset = upd["update_id"] + 1
                if "message" in upd:
                    threading.Thread(target=safe_run, args=(message_entry, upd["message"], "Message handler"), daemon=True).start()
                elif "guest_message" in upd:
                    threading.Thread(target=safe_run, args=(guest_entry, upd["guest_message"], "Guest handler"), daemon=True).start()
                elif "inline_query" in upd:
                    threading.Thread(target=safe_run, args=(inline_entry, upd["inline_query"], "Inline handler"), daemon=True).start()
                elif "my_chat_member" in upd:
                    threading.Thread(target=safe_run, args=(handle_my_chat_member, upd["my_chat_member"], "Chat member handler"), daemon=True).start()
                elif "stopped_message_generation" in upd:
                    STOPPED.add(upd["stopped_message_generation"].get("draft_id"))
                elif "callback_query" in upd:
                    threading.Thread(target=safe_run, args=(callback_entry, upd["callback_query"], "Callback handler"), daemon=True).start()
        except Exception as e:
            if _is_poll_transient(e):
                # Routine TG/network disconnect: log only, no owner
                # alert unless polling stays down >5 minutes.
                elapsed, backoff, recreate, alert = _poll_transient_failure(
                    poll_state, time.time())
                print(f"Polling transient disconnect "
                      f"#{poll_state['count']} (down {elapsed:.0f}s, "
                      f"retry in {backoff}s):", scrub(e))
                if recreate:
                    _recreate_session(
                        f"after {poll_state['count']} polling disconnects")
                if alert:
                    owner_alert(
                        "Polling loop",
                        f"Polling failing continuously for "
                        f"{elapsed / 60:.1f} min "
                        f"({poll_state['count']} attempts): {e}",
                        throttle_key="loop-down", window=1800)
                time.sleep(backoff)
            else:
                print("Loop error", scrub(e))
                owner_alert("Polling loop", e, throttle_key="loop")
                time.sleep(5)

if __name__ == "__main__":
    main()
