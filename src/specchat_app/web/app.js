const state = {
  sessionId: null,
  attachmentId: null,
  attachmentPreviewUrl: null,
  streaming: false,
  streamController: null,
  streamAssistant: null,
  lastRequest: null,
  lastAbortedPair: null,
  pendingDeleteSessionId: null,
};

const els = {
  historyList: document.getElementById("historyList"),
  btnNewChat: document.getElementById("btnNewChat"),
  chatPane: document.getElementById("chatPane"),
  fileInput: document.getElementById("fileInput"),
  uploadInfo: document.getElementById("uploadInfo"),
  promptInput: document.getElementById("promptInput"),
  btnSend: document.getElementById("btnSend"),
  tplUserMsg: document.getElementById("tplUserMsg"),
  tplAssistantMsg: document.getElementById("tplAssistantMsg"),
  confirmOverlay: document.getElementById("confirmOverlay"),
  btnCancelDelete: document.getElementById("btnCancelDelete"),
  btnConfirmDelete: document.getElementById("btnConfirmDelete"),
};

function fmtTime(ts) {
  if (!ts) return "未知时间";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

function clearChatPane() {
  els.chatPane.innerHTML = "";
}

function normalizePath(p) {
  return String(p || "").replaceAll("\\", "/");
}

function mapAssetPathToWebUrl(rawPath) {
  const p = normalizePath(rawPath).trim();
  if (!p) return null;
  if (p.startsWith("http://") || p.startsWith("https://")) return p;
  if (p.startsWith("/files/")) return p;

  const marker = "/src/agent/assets/";
  const idx = p.toLowerCase().indexOf(marker);
  if (idx >= 0) {
    return `/files/${p.slice(idx + marker.length)}`;
  }
  if (p.startsWith("src/agent/assets/")) {
    return `/files/${p.slice("src/agent/assets/".length)}`;
  }
  if (p.startsWith("outputs/") || p.startsWith("uploads/")) {
    return `/files/${p}`;
  }
  if (p.startsWith("/outputs/") || p.startsWith("/uploads/")) {
    return `/files${p}`;
  }
  return null;
}

function extractImageRefs(text) {
  const raw = String(text || "");
  const re = /([A-Za-z]:[^\s"'`]+\.png|\/?files\/[^\s"'`]+\.png|src\/agent\/assets\/[^\s"'`]+\.png|(?:outputs|uploads)\/[^\s"'`]+\.png|https?:\/\/[^\s"'`]+\.png)/gi;
  const refs = [];
  let m;
  while ((m = re.exec(raw)) !== null) {
    const u = mapAssetPathToWebUrl(m[1]);
    if (u && !refs.includes(u)) refs.push(u);
  }
  return refs;
}

function stripImageRefs(text) {
  const raw = String(text || "");
  const re = /([A-Za-z]:[^\s"'`]+\.png|\/?files\/[^\s"'`]+\.png|src\/agent\/assets\/[^\s"'`]+\.png|(?:outputs|uploads)\/[^\s"'`]+\.png|https?:\/\/[^\s"'`]+\.png)/gi;
  return raw.replace(re, "").replace(/\n{3,}/g, "\n\n").trim();
}

function renderInlineImages(container, urls) {
  container.innerHTML = "";
  (urls || []).forEach((u) => {
    const img = document.createElement("img");
    img.className = "inline-img";
    img.src = u;
    img.alt = "分析结果图";
    img.loading = "lazy";
    container.appendChild(img);
  });
}

function updateSendButton() {
  if (state.streaming) {
    els.btnSend.setAttribute("aria-label", "中断");
    els.btnSend.setAttribute("title", "中断");
    els.btnSend.classList.add("abort");
    return;
  }
  els.btnSend.setAttribute("aria-label", "发送");
  els.btnSend.setAttribute("title", "发送");
  els.btnSend.classList.remove("abort");
}

function appendUserMessage(text, attachmentUrl = null) {
  const node = els.tplUserMsg.content.firstElementChild.cloneNode(true);
  node.querySelector(".msg-body").textContent = text;

  const attBox = node.querySelector(".msg-attachment");
  const attImg = node.querySelector(".msg-attachment-img");
  if (attachmentUrl) {
    attImg.src = attachmentUrl;
    attBox.classList.remove("hidden");
  }

  els.chatPane.appendChild(node);
  node.scrollIntoView({ behavior: "smooth", block: "end" });
  return node;
}

function appendAssistantShell() {
  const node = els.tplAssistantMsg.content.firstElementChild.cloneNode(true);
  const actions = node.querySelector(".msg-actions");
  const btnRegen = node.querySelector(".btn-regenerate");
  const btnCopy = node.querySelector(".btn-copy");
  const inlineImages = node.querySelector(".msg-inline-images");

  btnRegen.addEventListener("click", async () => {
    if (state.streaming || !state.lastRequest) return;
    await sendMessage({
      queryOverride: state.lastRequest.query,
      attachmentRefOverride: state.lastRequest.attachmentRef,
      attachmentPreviewUrlOverride: state.lastRequest.attachmentPreviewUrl,
      isRegenerate: true,
    });
  });
  btnCopy.addEventListener("click", async () => {
    const finalText = node.querySelector(".final-text").textContent || "";
    const thoughtText = node.querySelector(".thought-text").textContent || "";
    const content = (finalText || thoughtText).trim();
    if (!content) return;
    try {
      await navigator.clipboard.writeText(content);
      btnCopy.textContent = "已复制";
      setTimeout(() => {
        btnCopy.textContent = "复制内容";
      }, 1200);
    } catch {
      window.alert("复制失败，请检查浏览器权限");
    }
  });

  els.chatPane.appendChild(node);
  node.scrollIntoView({ behavior: "smooth", block: "end" });
  return {
    root: node,
    thoughtText: node.querySelector(".thought-text"),
    finalText: node.querySelector(".final-text"),
    actions,
    inlineImages,
  };
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
  return await resp.json();
}

async function createNewSession(reload = true) {
  const data = await apiJson("/api/sessions/new", { method: "POST" });
  state.sessionId = data.session_id;
  state.attachmentId = null;
  state.attachmentPreviewUrl = null;
  state.lastRequest = null;
  state.lastAbortedPair = null;
  els.uploadInfo.textContent = "未选择附件";
  clearChatPane();
  if (reload) {
    await loadHistory();
  }
}

function buildHistoryItem(s) {
  const div = document.createElement("div");
  div.className = "history-item" + (s.session_id === state.sessionId ? " active" : "");
  const sid = s.session_id;
  div.innerHTML = `
    <div class="hid-line-1">${s.session_id}</div>
    <div class="hid-line-2">更新: ${fmtTime(s.updated_at)}</div>
    <div class="hid-line-2">轮次: ${s.turn_count} | 附件: ${s.attachment_count}</div>
    <button class="history-kebab" title="更多操作">...</button>
    <div class="history-menu" style="display:none;">
      <button class="menu-delete">删除</button>
    </div>
  `;
  div.addEventListener("click", async () => {
    await loadSession(sid);
    await loadHistory();
  });

  const kebab = div.querySelector(".history-kebab");
  const menu = div.querySelector(".history-menu");
  const deleteBtn = div.querySelector(".menu-delete");

  kebab.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.style.display = menu.style.display === "none" ? "block" : "none";
  });

  deleteBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.style.display = "none";
    state.pendingDeleteSessionId = sid;
    els.confirmOverlay.classList.remove("hidden");
  });

  return div;
}

async function deleteSession(sessionId) {
  const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
  if (!resp.ok) {
    throw new Error(await resp.text());
  }
  return await resp.json();
}

async function loadHistory() {
  const data = await apiJson("/api/sessions");
  const sessions = data.sessions || [];
  els.historyList.innerHTML = "";
  sessions.forEach((s) => els.historyList.appendChild(buildHistoryItem(s)));
}

function renderTurn(role, text) {
  if (role === "user") {
    appendUserMessage(text || "", null);
    return;
  }

  const shell = appendAssistantShell();
  const raw = text || "";
  const marker = "[最终结果]";
  const idx = raw.indexOf(marker);
  let finalRaw = "";
  if (idx >= 0) {
    shell.thoughtText.textContent = raw.slice(0, idx).replaceAll("[深度思考]", "").trim();
    finalRaw = raw.slice(idx + marker.length).trim();
    shell.finalText.textContent = stripImageRefs(finalRaw);
  } else {
    shell.thoughtText.textContent = raw.replaceAll("[深度思考]", "").trim();
  }

  const imgs = extractImageRefs(finalRaw || raw);
  renderInlineImages(shell.inlineImages, imgs);
  shell.actions.classList.remove("hidden");
}

async function loadSession(sessionId) {
  const data = await apiJson(`/api/sessions/${encodeURIComponent(sessionId)}`);
  state.sessionId = sessionId;
  state.attachmentId = data.active_attachment_id || null;
  state.attachmentPreviewUrl = null;
  const attachments = data.attachments || [];
  if (state.attachmentId) {
    const current = attachments.find((a) => a.attachment_id === state.attachmentId);
    if (current && current.stored_path) {
      state.attachmentPreviewUrl = mapAssetPathToWebUrl(current.stored_path);
    }
  }
  els.uploadInfo.textContent = state.attachmentId ? `已选附件: ${state.attachmentId}` : "未选择附件";

  clearChatPane();
  const turns = data.turns || [];
  if (!turns.length) {
    els.chatPane.innerHTML = '<div class="welcome-card"><h1>欢迎来到SpecChat</h1><p>开始输入你的频谱分析问题。</p></div>';
    return;
  }

  turns.forEach((t) => renderTurn(t.role, t.content));
}

async function uploadAttachment(file) {
  if (!file) return;
  if (!state.sessionId) {
    await createNewSession(false);
  }

  if (!file.name.toLowerCase().endsWith(".png")) {
    throw new Error("当前仅支持 PNG 文件");
  }

  const form = new FormData();
  form.append("session_id", state.sessionId);
  form.append("file", file);

  const resp = await fetch("/api/attachments/upload", {
    method: "POST",
    body: form,
  });
  if (!resp.ok) {
    throw new Error(await resp.text());
  }
  const data = await resp.json();
  state.attachmentId = data.attachment_id;
  state.attachmentPreviewUrl = mapAssetPathToWebUrl(data.stored_path) || state.attachmentPreviewUrl;
  els.uploadInfo.textContent = `已上传: ${data.original_name} (${data.attachment_id})`;
  await loadHistory();
}

function decodeSseFrame(frame) {
  const lines = frame.split("\n");
  const dataLines = lines
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trim());
  if (!dataLines.length) return null;
  const payload = dataLines.join("\n");
  try {
    return JSON.parse(payload);
  } catch {
    return null;
  }
}

function abortCurrentStream() {
  if (!state.streaming || !state.streamController) return;
  state.streamController.abort();
}

async function sendMessage(options = {}) {
  if (state.streaming) {
    abortCurrentStream();
    return;
  }

  const query = (options.queryOverride || els.promptInput.value || "").trim();
  if (!query) return;

  const attachmentRef = options.attachmentRefOverride || state.attachmentId;
  const attachmentPreviewUrl = options.attachmentPreviewUrlOverride || state.attachmentPreviewUrl;

  if (!state.sessionId) {
    await createNewSession(false);
  }

  if (options.isRegenerate && state.lastAbortedPair) {
    try {
      state.lastAbortedPair.userNode?.remove();
      state.lastAbortedPair.assistantNode?.remove();
    } catch {
      // ignore DOM cleanup error
    }
    state.lastAbortedPair = null;
  }

  const userNode = appendUserMessage(query, attachmentPreviewUrl || null);
  const assistant = appendAssistantShell();
  const assistantNode = assistant.root;
  if (!options.queryOverride) {
    els.promptInput.value = "";
  }

  state.streaming = true;
  state.streamAssistant = assistant;
  state.streamController = new AbortController();
  state.lastRequest = {
    query,
    attachmentRef,
    attachmentPreviewUrl: attachmentPreviewUrl || null,
  };
  updateSendButton();

  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.streamController.signal,
      body: JSON.stringify({
        session_id: state.sessionId,
        query,
        attachment_ref: attachmentRef,
      }),
    });

    if (!resp.ok || !resp.body) {
      throw new Error(await resp.text());
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalRawText = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIndex = buffer.indexOf("\n\n");
      while (sepIndex >= 0) {
        const frame = buffer.slice(0, sepIndex);
        buffer = buffer.slice(sepIndex + 2);
        const evt = decodeSseFrame(frame);

        if (evt) {
          if (evt.type === "image") {
            const u = mapAssetPathToWebUrl(evt.path);
            if (u) {
              const merged = Array.from(new Set([...(extractImageRefs(finalRawText)), u]));
              renderInlineImages(assistant.inlineImages, merged);
            }
            sepIndex = buffer.indexOf("\n\n");
            continue;
          }

          if (evt.type === "delta") {
            if (evt.phase === "thought") {
              assistant.thoughtText.textContent += evt.text;
            } else {
              finalRawText += evt.text;
              assistant.finalText.textContent = stripImageRefs(finalRawText);
              const imgUrls = extractImageRefs(finalRawText);
              renderInlineImages(assistant.inlineImages, imgUrls);
            }
          }
          if (evt.type === "error") {
            assistant.finalText.textContent += `\n[错误] ${evt.message}`;
          }
        }

        sepIndex = buffer.indexOf("\n\n");
      }
      assistant.root.scrollIntoView({ behavior: "smooth", block: "end" });
    }

    await loadHistory();
  } catch (err) {
    if (err && err.name === "AbortError") {
      assistant.finalText.textContent += "\n[已中断] 已停止当前生成。";
      state.lastAbortedPair = { userNode, assistantNode };
    } else {
      assistant.finalText.textContent += `\n[异常] ${err.message || err}`;
      state.lastAbortedPair = null;
    }
  } finally {
    state.streaming = false;
    state.streamController = null;
    state.streamAssistant = null;
    assistant.actions.classList.remove("hidden");
    if (!state.streaming) {
      // keep lastAbortedPair only for AbortError path
      if (!(assistant.finalText.textContent || "").includes("[已中断]")) {
        state.lastAbortedPair = null;
      }
    }
    updateSendButton();
  }
}

async function bootstrap() {
  els.btnNewChat.addEventListener("click", async () => {
    await createNewSession(true);
  });

  els.fileInput.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    try {
      await uploadAttachment(file);
    } catch (err) {
      window.alert(`上传失败: ${err.message || err}`);
    }
  });

  els.btnSend.addEventListener("click", () => {
    void sendMessage();
  });
  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!state.streaming) {
        void sendMessage();
      }
    }
  });

  els.btnCancelDelete.addEventListener("click", () => {
    state.pendingDeleteSessionId = null;
    els.confirmOverlay.classList.add("hidden");
  });

  els.btnConfirmDelete.addEventListener("click", async () => {
    const sid = state.pendingDeleteSessionId;
    if (!sid) {
      els.confirmOverlay.classList.add("hidden");
      return;
    }

    try {
      await deleteSession(sid);
      if (state.sessionId === sid) {
        await createNewSession(false);
        await loadSession(state.sessionId);
      }
      await loadHistory();
    } catch (err) {
      window.alert(`删除失败: ${err.message || err}`);
    } finally {
      state.pendingDeleteSessionId = null;
      els.confirmOverlay.classList.add("hidden");
    }
  });

  document.addEventListener("click", () => {
    document.querySelectorAll(".history-menu").forEach((m) => {
      m.style.display = "none";
    });
  });

  await createNewSession(false);
  await loadHistory();
  await loadSession(state.sessionId);
  updateSendButton();
}

void bootstrap();
