"use strict";

const $ = id => document.getElementById(id);
const narrow = matchMedia("(max-width: 880px)");
const overlay = matchMedia("(max-width: 1100px)");
const input = $("prompt");
const drafts = new Map(), sending = new Set();
let sid = sessionStorage.getItem("mini.sid") || "";
let sessions = [], turns = [], selected, version = 0, loading = false;

function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  svg.classList.add("icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}
function notice(msg = "", confirmed = false) {
  $("notice").classList.toggle("confirmed",confirmed);
  $("notice").textContent = msg;
  $("notice").hidden = !msg;
}
async function api(path, body) {
  const options = body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  } : {};
  let response, data;
  try {
    response = await fetch("/sessions" + path, {...options, signal: AbortSignal.timeout(110000)});
    data = await response.json();
  } catch {
    throw new Error("未收到完整响应，请检查本机服务。");
  }
  if (!response.ok) {
    const error = new Error(data.detail || "请求失败，请稍后重试。");
    error.rejected = response.status < 500 && !response.headers.has("Retry-After");
    throw error;
  }
  return data;
}

function panels(nav, trace) {
  $("sidebar").hidden = !nav;
  $("inspector").hidden = !trace;
  $("trace-toggle").setAttribute("aria-expanded", trace);
  $("toggle").setAttribute("aria-expanded", nav);
  $("veil").hidden = !(nav && narrow.matches || trace && overlay.matches);
  for (const btn of document.querySelectorAll("[data-trace]")) {
    btn.setAttribute("aria-pressed", trace && btn.dataset.trace === selected?.turn_id);
  }
}
const closeOverlays = () => panels(!narrow.matches && !$("sidebar").hidden,
                                    !overlay.matches && !$("inspector").hidden);
$("veil").onclick = closeOverlays;
$("toggle").onclick = () => panels($("sidebar").hidden, !overlay.matches && !$("inspector").hidden);
$("close-nav").onclick = closeOverlays;
$("close-trace").onclick = () => panels(!$("sidebar").hidden, false);
$("trace-toggle").onclick = () => panels(!narrow.matches && !$("sidebar").hidden, $("inspector").hidden);
narrow.onchange = () => panels(!narrow.matches, false);
overlay.onchange = closeOverlays;
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !$("dialog").open) panels(!narrow.matches && !$("sidebar").hidden, false);
});

const sources = {
  planner:["任务规划","layers"], context:["上下文管理","layers"], model:["模型决策","spark"],
  search:["搜索制度","search"], calculator:["计算器","calculator"], create_todo:["创建待办","todo"],
  list_todos:["查询待办","chat"], request:["请求恢复","refresh"]
};
const labels = {
  answer:"直接回答", ok:"成功", final:"生成答复", tool_calls:"请求调用工具", retry:"重试",
  timeout_retry:"超时，准备重试", transient_retry:"暂时失败，准备重试", recovered:"复用已有结果",
  restored:"找回原记录", replayed:"复用历史回执", compressed:"已压缩", trimmed:"已裁剪",
  skipped_limit:"超出摘要预算", summary_error:"摘要失败，保留原文", invalid_summary:"摘要无效",
  error:"失败", unknown:"结果待核对", invalid_arguments:"参数无效", input_error:"输入错误",
  conflict:"写入冲突", tool_timeout:"工具超时", skipped_timeout:"超时未执行", running:"待核对"
};
const duration = ms => ms >= 1000 ? (ms/1000).toFixed(2) + " s" : ms + " ms";
const toolCount = t => new Set(t.trace.map(e => e.call_id).filter(Boolean)).size;

function eventRow(event, note) {
  const [title, glyph] = sources[event.source] || [event.source,"tools"];
  let status = labels[event.status] || event.status;
  if (note && event.status === "ok") status = note;
  if (event.source === "planner" && !labels[event.status]) {
    status = event.status.split(",").map(n => sources[n]?.[0] || n).join(" → ");
  }
  if (event.attempt > 1) status += " · 第 " + event.attempt + " 次";
  if (event.record_id) status += " · #" + event.record_id;
  const detail = node("details"), row = node("summary"), info = node("div");
  const tile = node("span", "", "tile " + (event.source === "model" ? "blue" : event.operation_id ? "amber" : ""));
  tile.append(icon(glyph));
  info.append(node("strong", title), node("p", status));
  row.append(tile, info, node("time", duration(event.duration_ms)), icon("down"));
  const fields = Object.entries(event).filter(([,v]) => v !== null)
    .map(([k,v]) => k + "  " + (typeof v === "object" ? JSON.stringify(v,null,2) : v));
  detail.append(row, node("pre", fields.join("\n")));
  return detail;
}

function timeline(turn) {
  selected = turn;
  const box = $("timeline");
  box.replaceChildren();
  if (!turn?.trace.length) {
    const msg = !turn ? "发送消息后，在这里查看实际执行步骤。" :
      turn.status === "running" ? "请求结束后显示本轮轨迹。" : "这个回合没有留存轨迹。";
    box.append(node("p", msg, "hint"));
    return;
  }
  const summary = node("div","","summary");
  const done = turn.status === "completed";
  const total = turn.trace.reduce((n,e) => n + e.duration_ms,0);
  summary.append(node("span",done ? "已完成" : "未完成",done ? "ok" : "error"),
    node("span", toolCount(turn) + " 次工具调用"), node("span","事件合计 " + duration(total)));
  const heading = node("p",turn.prompt,"cut");
  heading.title = turn.prompt;
  box.append(heading,summary,...turn.trace.map(e => eventRow(e,turn.notes?.[e.call_id])));
  box.scrollTop = 0;
}

function renderTurn(t) {
  const article = node("article"), reply = node("div","","reply");
  const content = node("div"), mark = node("img");
  mark.src = "/mark.svg";
  mark.alt = "";
  content.append(node("strong","MiniAgent"));
  if (t.status === "running") {
    if (sending.has(sid)) content.append(node("p","正在处理","pending"));
    else {
      content.append(node("p",t.answer || "这次请求尚未确认结果，可用原编号继续核对。","error"));
      const retry = node("button","用原编号核对","recover");
      retry.prepend(icon("refresh"));
      retry.onclick = () => send(sid, {turn_id:t.turn_id,prompt:t.prompt});
      content.append(retry);
    }
  } else {
    const done = t.status === "completed";
    content.append(node("p", (done ? "" : "未完成 · ") + (t.answer || "没有留存答复"),done ? "" : "error"));
    if (t.trace.length) {
      const count = toolCount(t);
      const btn = node("button",count ? "调用工具 " + count + " 次 · 查看轨迹" : "查看执行轨迹");
      btn.dataset.trace = t.turn_id;
      btn.prepend(icon("trace"));
      btn.append(icon("arrow"));
      btn.onclick = () => {
        timeline(t);
        panels(!narrow.matches && !$("sidebar").hidden,true);
      };
      content.append(btn);
    }
  }
  reply.append(mark,content);
  article.append(node("p",t.prompt,"question"),reply);
  return article;
}

function canSend() {
  $("send").disabled = loading || sending.has(sid) || !input.value.trim()
    || turns.some(t => t.status === "running");
}
function draw() {
  $("welcome").hidden = turns.length > 0;
  $("messages").hidden = !turns.length;
  $("messages").replaceChildren(...turns.map(renderTurn));
  timeline(turns.at(-1));
  panels(!$("sidebar").hidden, !$("inspector").hidden);
  $("scroll").scrollTop = turns.length ? $("scroll").scrollHeight : 0;
  canSend();
}
function sidebar() {
  $("title").textContent = sessions.find(item => item.id === sid)?.title || "新对话";
  $("sessions").replaceChildren(...sessions.map(item => {
    const btn = node("button");
    btn.append(icon("chat"),node("span", item.title));
    btn.title = item.title;
    if (sid === item.id) btn.setAttribute("aria-current","page");
    btn.onclick = () => openSession(item.id);
    return btn;
  }));
  if (!sessions.length) $("sessions").append(node("p","暂无历史会话","hint"));
}

// The current tab owns its selection and unresolved request. Other tabs share only SQLite.
const pendingKey = id => "mini.pending." + id;
async function refresh() {
  try {
    const data = await api("");
    sessions = data.sessions;
    $("mode").textContent = data.model === "离线测试" ? "离线测试" : "本地模型";
    $("model-name").textContent = data.model;
    sidebar();
  } catch (err) { notice(err.message); }
}

async function openSession(id) {
  const current = ++version;
  if (sid !== id) {
    drafts.set(sid,input.value);
    input.value = drafts.get(id) || "";
  }
  sid = id;
  sessionStorage.setItem("mini.sid",id);
  notice();
  sidebar();
  closeOverlays();
  turns = [];
  loading = true;
  draw();
  try {
    const data = id ? await api("/" + encodeURIComponent(id) + "/messages") : {turns:[]};
    if (version !== current) return;
    turns = data.turns;
    const key = pendingKey(id);
    const saved = JSON.parse(sessionStorage.getItem(key) || "null");
    if (saved) {
      const known = turns.find(t => t.turn_id === saved.turn_id);
      if (!known) turns.push({...saved,status:"running",trace:[]});
      else if (known.status !== "running") sessionStorage.removeItem(key);
    }
    loading = false;
    draw();
  } catch (err) {
    if (version === current) notice(err.message + " 请刷新会话列表或新建会话。");
  }
}

async function send(id, body) {
  if (sending.has(id) || loading) return;
  ++version;
  sending.add(id);
  sessionStorage.setItem(pendingKey(id),JSON.stringify(body));
  const pending = {...body,status:"running",trace:[]};
  turns = turns.filter(t => t.turn_id !== body.turn_id);
  turns.push(pending);
  notice();
  draw();
  try {
    const result = await api("/" + encodeURIComponent(id) + "/chat",body);
    if (result.status !== "unknown") sessionStorage.removeItem(pendingKey(id));
    if (sid !== id) return;
    // A replay event describes delivery. Load the original execution from history.
    if (result.trace[0]?.status === "replayed") {
      await openSession(id);
      if (sid === id && !loading) notice("已核对原请求，以下为历史结果。",true);
    } else {
      turns = turns.filter(t => t.turn_id !== body.turn_id);
      turns.push({...body,...result,status:result.status === "unknown" ? "running" : result.status});
    }
  } catch (err) {
    if (err.rejected) sessionStorage.removeItem(pendingKey(id));
    if (sid !== id) return;
    notice(err.message);
    if (err.rejected) {
      turns = turns.filter(t => t.turn_id !== body.turn_id);
      if (!input.value) input.value = body.prompt;
    }
  } finally {
    sending.delete(id);
    if (sid === id) draw();
    await refresh();
  }
}

$("new").onclick = () => {
  $("name").value = "";
  $("create-error").textContent = "";
  $("dialog").showModal();
};
$("cancel").onclick = () => $("dialog").close();
$("create").onsubmit = async e => {
  e.preventDefault();
  $("confirm").disabled = true;
  try {
    const name = $("name").value.trim();
    const created = await api("",name ? {name} : {});
    $("dialog").close();
    await openSession(created.id);
    await refresh();
    input.focus();
  } catch (err) {
    $("create-error").textContent = err.message;
  } finally { $("confirm").disabled = false; }
};
$("refresh").onclick = async () => {
  await openSession(sid);
  await refresh();
};
$("composer").onsubmit = async e => {
  e.preventDefault();
  if ($("send").disabled) return;
  const prompt = input.value.trim();
  if (!sid) {
    const current = ++version;
    loading = true;
    canSend();
    try {
      const created = await api("",{});
      if (current !== version) return;
      sid = created.id;
      sessionStorage.setItem("mini.sid",sid);
      refresh();
    } catch (err) {
      notice(err.message);
      return;
    } finally {
      if (current === version) {
        loading = false;
        canSend();
      }
    }
  }
  input.value = "";
  await send(sid,{turn_id:crypto.randomUUID(),prompt});
};
input.oninput = canSend;
input.onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
};
for (const btn of document.querySelectorAll("[data-prompt]")) {
  btn.onclick = () => {
    input.value = btn.dataset.prompt;
    canSend();
    input.focus();
  };
}
panels(!narrow.matches,false);
openSession(sid);
refresh();
