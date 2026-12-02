const state = {
  sessionId: createSessionId(),
  busy: false,
  status: null,
  pendingFiles: [],
  strategy: "multi_query",
};

const elements = {
  status: document.querySelector("#service-status"),
  statusText: document.querySelector("#status-text"),
  refreshStatus: document.querySelector("#refresh-status"),
  newSession: document.querySelector("#new-session"),
  documentCount: document.querySelector("#document-count"),
  chunkCount: document.querySelector("#chunk-count"),
  retrievalMode: document.querySelector("#retrieval-mode"),
  retrievalDetail: document.querySelector("#retrieval-detail"),
  llmMode: document.querySelector("#llm-mode"),
  documentList: document.querySelector("#document-list"),
  documentListCount: document.querySelector("#document-list-count"),
  featureCount: document.querySelector("#feature-count"),
  featureList: document.querySelector("#feature-list"),
  pipelineStats: document.querySelector("#pipeline-stats"),
  uploadForm: document.querySelector("#upload-form"),
  uploadButton: document.querySelector("#upload-button"),
  fileInput: document.querySelector("#file-input"),
  dropzone: document.querySelector("#dropzone"),
  selectedFiles: document.querySelector("#selected-files"),
  chatLog: document.querySelector("#chat-log"),
  emptyState: document.querySelector("#empty-state"),
  chatForm: document.querySelector("#chat-form"),
  questionInput: document.querySelector("#question-input"),
  strategy: document.querySelector("#rag-strategy"),
  sendButton: document.querySelector("#send-button"),
  toastRegion: document.querySelector("#toast-region"),
};

const ALLOWED_EXTENSIONS = new Set([
  "md",
  "txt",
  "pdf",
  "docx",
  "pptx",
  "xlsx",
  "html",
  "csv",
  "json",
]);

const FRIENDLY_MODES = {
  bm25: "BM25 关键词检索",
  "hybrid-bm25-vector": "BM25 + 向量混合检索",
};

const PROGRESS_LABELS = {
  QueryPlanned: "已理解问题并生成检索查询",
  RetrievedEvidence: "已找到可用的文档证据",
  AnswerDrafted: "答案已生成，正在检查引用",
  NoEvidenceFound: "没有找到足够可靠的证据",
  WorkflowFailed: "处理失败",
};

const STRATEGY_LABELS = {
  standard: "标准 RAG",
  multi_query: "多查询 RAG",
  precise: "精准 RAG",
  native: "LlamaIndex 原生",
};

const MODE_LABELS = {
  "llm-grounded": "DeepSeek 基于证据生成",
  "local-extractive": "本地抽取式回答",
  "local-fallback": "本地降级回答",
  "llama-native": "LlamaIndex 原生引擎",
  abstain: "证据不足 · 已拒答",
};

function init() {
  bindEvents();
  autoResizeTextarea();
  loadHealth();
}

function bindEvents() {
  elements.refreshStatus.addEventListener("click", loadHealth);
  elements.newSession.addEventListener("click", startNewSession);
  elements.questionInput.addEventListener("input", () => {
    autoResizeTextarea();
    updateSendState();
  });
  elements.questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      elements.chatForm.requestSubmit();
    }
  });
  elements.strategy.addEventListener("change", () => {
    state.strategy = elements.strategy.value;
  });
  elements.chatForm.addEventListener("submit", handleQuestionSubmit);
  elements.uploadForm.addEventListener("submit", handleUpload);
  elements.fileInput.addEventListener("change", () => {
    setPendingFiles(Array.from(elements.fileInput.files || []));
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    elements.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      elements.dropzone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    elements.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      elements.dropzone.classList.remove("is-dragging");
    });
  });
  elements.dropzone.addEventListener("drop", (event) => {
    setPendingFiles(Array.from(event.dataTransfer?.files || []));
  });

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      elements.questionInput.value = button.dataset.prompt || "";
      elements.questionInput.focus();
      autoResizeTextarea();
      updateSendState();
    });
  });

  elements.chatLog.addEventListener("click", handleChatAction);
}

function createSessionId() {
  return `ui-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

async function requestJSON(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `请求失败（${response.status}）`;
    try {
      const body = await response.json();
      message = body.detail || message;
    } catch {
      // Keep the HTTP status fallback.
    }
    throw new Error(message);
  }
  return response.json();
}

async function loadHealth() {
  elements.refreshStatus.disabled = true;
  try {
    const health = await requestJSON("/health");
    state.status = health;
    renderHealth(health);
  } catch (error) {
    elements.status.querySelector(".status-dot").classList.add("is-error");
    elements.statusText.textContent = "知识库连接失败";
    showToast(error.message, "error");
  } finally {
    elements.refreshStatus.disabled = false;
  }
}

function renderHealth(health) {
  elements.documentCount.textContent = String(health.documents ?? 0);
  elements.chunkCount.textContent = String(health.chunks ?? 0);
  elements.retrievalMode.textContent = health.ready ? "就绪" : "待上传";
  elements.retrievalDetail.textContent =
    FRIENDLY_MODES[health.retrieval_mode] || health.retrieval_mode || "—";
  elements.llmMode.textContent = formatModelMode(health.llm_mode);
  elements.llmMode.title = health.llm_mode || "";
  renderCapabilities(health);

  elements.status.classList.remove("is-error");
  elements.status.querySelector(".status-dot").classList.remove("is-loading");
  elements.statusText.textContent = health.ready
    ? `已连接 · ${health.documents} 份文档`
    : "知识库为空";

  const files = Array.isArray(health.files) ? health.files : [];
  elements.documentListCount.textContent = String(files.length);
  if (!files.length) {
    elements.documentList.innerHTML =
      '<li class="empty-documents">暂无文档，请先上传</li>';
  } else {
    elements.documentList.replaceChildren(
      ...files.map((file) => {
        const item = document.createElement("li");
        item.title = file;
        const name = document.createElement("span");
        name.className = "file-name";
        name.textContent = file;
        item.append(name);
        return item;
      }),
    );
  }

  if (health.warnings?.length) {
    health.warnings.forEach((warning) => showToast(warning, "error"));
  }
}

function renderCapabilities(health) {
  const features = Array.isArray(health.features) ? health.features : [];
  elements.featureCount.textContent = String(features.length);
  elements.featureList.replaceChildren(
    ...features.map((feature) => {
      const item = document.createElement("li");
      item.textContent = feature;
      return item;
    }),
  );
  if (!features.length) {
    elements.featureList.innerHTML = "<li>知识库尚未加载</li>";
  }
  const stats = health.pipeline_stats || {};
  if (stats.pipeline_nodes) {
    elements.pipelineStats.textContent =
      `Pipeline ${stats.pipeline_nodes} 节点 · Docstore ${stats.docstore_documents || 0} 文档 · Cache ${stats.cache_entries || 0} 项`;
  } else {
    elements.pipelineStats.textContent = "";
  }
}

function formatModelMode(mode = "") {
  if (mode.startsWith("openai-compatible:")) {
    return mode.replace("openai-compatible:", "");
  }
  return mode || "—";
}

function setPendingFiles(files) {
  const invalid = files.filter((file) => {
    const extension = file.name.split(".").pop()?.toLowerCase() || "";
    return !ALLOWED_EXTENSIONS.has(extension);
  });
  if (invalid.length) {
    showToast(`不支持：${invalid.map((file) => file.name).join("、")}`, "error");
  }
  state.pendingFiles = files.filter((file) => !invalid.includes(file));
  renderPendingFiles();
}

function renderPendingFiles() {
  elements.selectedFiles.replaceChildren(
    ...state.pendingFiles.map((file, index) => {
      const item = document.createElement("div");
      item.className = "selected-file";
      const label = document.createElement("span");
      label.textContent = `${file.name} · ${formatBytes(file.size)}`;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.setAttribute("aria-label", `移除 ${file.name}`);
      remove.textContent = "×";
      remove.addEventListener("click", () => {
        state.pendingFiles.splice(index, 1);
        renderPendingFiles();
      });
      item.append(label, remove);
      return item;
    }),
  );
  elements.uploadButton.disabled = state.pendingFiles.length === 0;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

async function handleUpload(event) {
  event.preventDefault();
  if (!state.pendingFiles.length) return;

  const formData = new FormData();
  state.pendingFiles.forEach((file) => formData.append("files", file));
  elements.uploadButton.disabled = true;
  elements.uploadButton.textContent = "正在解析并建立索引…";

  try {
    const result = await requestJSON("/documents", {
      method: "POST",
      body: formData,
    });
    state.pendingFiles = [];
    elements.fileInput.value = "";
    renderPendingFiles();
    renderHealth(result);
    showToast(`已索引 ${result.ingested_files.join("、")}，现在可以提问了。`);
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    elements.uploadButton.textContent = "上传并建立索引";
    elements.uploadButton.disabled = state.pendingFiles.length === 0;
  }
}

function autoResizeTextarea() {
  elements.questionInput.style.height = "auto";
  elements.questionInput.style.height =
    `${Math.min(elements.questionInput.scrollHeight, 150)}px`;
}

function updateSendState() {
  elements.sendButton.disabled =
    state.busy || elements.questionInput.value.trim().length === 0;
}

async function handleQuestionSubmit(event) {
  event.preventDefault();
  const question = elements.questionInput.value.trim();
  if (!question || state.busy) return;

  state.busy = true;
  elements.chatLog.setAttribute("aria-busy", "true");
  elements.strategy.disabled = true;
  elements.questionInput.value = "";
  autoResizeTextarea();
  updateSendState();
  hideEmptyState();
  appendUserMessage(question);
  const assistant = appendAssistantMessage();

  try {
    await streamAnswer(question, assistant);
  } catch (error) {
    renderAssistantError(assistant, question, error.message);
  } finally {
    state.busy = false;
    elements.chatLog.removeAttribute("aria-busy");
    elements.strategy.disabled = false;
    updateSendState();
    elements.questionInput.focus();
  }
}

function hideEmptyState() {
  elements.emptyState?.remove();
}

function appendUserMessage(question) {
  const article = document.createElement("article");
  article.className = "message user";
  article.dataset.testid = "user-message";

  const content = document.createElement("div");
  content.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "你";
  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  const text = document.createElement("div");
  text.className = "answer-text";
  text.textContent = question;
  bubble.append(text);
  content.append(label, bubble);
  article.append(content);
  elements.chatLog.append(article);
  scrollToBottom();
}

function appendAssistantMessage() {
  const article = document.createElement("article");
  article.className = "message assistant";
  article.dataset.testid = "assistant-message";
  article.dataset.state = "loading";

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = "知";
  avatar.setAttribute("aria-hidden", "true");

  const content = document.createElement("div");
  content.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "知问 Agent";
  const bubble = document.createElement("div");
  bubble.className = "message-bubble";

  const progress = document.createElement("div");
  progress.className = "progress-zone";
  progress.dataset.testid = "progress-zone";
  progress.innerHTML = `
    <div class="progress-step is-active">
      <span>正在搜索文档并规划答案</span>
      <span class="typing-dots" aria-hidden="true"><i></i><i></i><i></i></span>
    </div>
  `;
  bubble.append(progress);
  content.append(label, bubble);
  article.append(avatar, content);
  elements.chatLog.append(article);
  scrollToBottom();
  return article;
}

async function streamAnswer(question, assistant) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 100_000);
  const response = await fetch("/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      session_id: state.sessionId,
      strategy: state.strategy,
    }),
    signal: controller.signal,
  });

  if (!response.ok || !response.body) {
    window.clearTimeout(timeout);
    throw new Error(`问答请求失败（${response.status}）`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult = null;

  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const parsed = consumeSSE(buffer, assistant);
      buffer = parsed.remaining;
      for (const item of parsed.messages) {
        if (item.event === "completed") {
          finalResult = item.data?.data;
        }
        if (item.event === "error") {
          throw new Error(item.data?.data?.message || "Agent 处理失败");
        }
        updateProgressFromEvent(item, assistant);
      }
      if (done) break;
    }
  } finally {
    window.clearTimeout(timeout);
    reader.releaseLock();
  }

  if (!finalResult) {
    throw new Error("Agent 没有返回完整结果，请重试。");
  }
  renderAssistantResult(assistant, finalResult, question);
}

function consumeSSE(buffer, assistant) {
  const messages = [];
  let boundary = buffer.indexOf("\n\n");
  while (boundary >= 0) {
    const raw = buffer.slice(0, boundary);
    buffer = buffer.slice(boundary + 2);
    const eventMatch = raw.match(/^event:\s*(.+)$/m);
    const dataLines = raw
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart());
    if (eventMatch && dataLines.length) {
      try {
        messages.push({
          event: eventMatch[1].trim(),
          data: JSON.parse(dataLines.join("\n")),
        });
      } catch {
        // Ignore malformed event fragments and keep reading.
      }
    }
    boundary = buffer.indexOf("\n\n");
  }
  return { messages, remaining: buffer };
}

function updateProgressFromEvent(item, assistant) {
  if (!item.data?.event_type) return;
  if (!["ProgressEvent", "QueryPlanned", "RetrievedEvidence", "AnswerDrafted", "NoEvidenceFound"].includes(item.data.event_type)) {
    return;
  }
  const progress = assistant.querySelector(".progress-zone");
  if (!progress) return;

  const eventType = item.data.event_type;
  let text = PROGRESS_LABELS[eventType] || item.data.data?.message;
  if (eventType === "QueryPlanned") {
    text = `检索问题：${item.data.data?.retrieval_query || "已规划"}`;
  }
  if (eventType === "RetrievedEvidence") {
    text = `已找到 ${item.data.data?.evidence?.length || 0} 条证据`;
  }
  if (eventType === "ProgressEvent") {
    text = item.data.data?.message || text;
  }
  if (!text) return;

  const row = document.createElement("div");
  row.className = "progress-step is-done";
  row.textContent = text;
  progress.append(row);
  while (progress.children.length > 3) {
    progress.firstElementChild.remove();
  }
  scrollToBottom();
}

function renderAssistantResult(assistant, result, question) {
  assistant.dataset.state = result.mode === "abstain" ? "abstain" : "complete";
  assistant.dataset.strategy = result.strategy || "standard";
  const bubble = assistant.querySelector(".message-bubble");
  const progress = bubble.querySelector(".progress-zone");
  progress?.remove();

  const answer = document.createElement("div");
  answer.className = "answer-text";
  answer.dataset.testid = "answer-text";
  renderAnswerHTML(answer, result.answer || "");
  bubble.append(answer);

  const meta = document.createElement("div");
  meta.className = "answer-meta";
  const modeChip = document.createElement("span");
  modeChip.className = "meta-chip";
  modeChip.textContent = MODE_LABELS[result.mode] || result.mode;
  if (result.mode === "abstain") modeChip.classList.add("abstain");
  const strategyChip = document.createElement("span");
  strategyChip.className = "meta-chip";
  strategyChip.textContent =
    STRATEGY_LABELS[result.strategy] || result.strategy || "RAG";
  const nativeEngine = result.diagnostics?.native_engine;
  if (nativeEngine) {
    const engineChip = document.createElement("span");
    engineChip.className = "meta-chip";
    engineChip.textContent = nativeEngine;
    meta.append(engineChip);
  }
  const latencyChip = document.createElement("span");
  latencyChip.className = "meta-chip";
  latencyChip.textContent = `耗时 ${formatDuration(result.elapsed_ms || 0)}`;
  meta.append(modeChip, strategyChip, latencyChip);
  bubble.append(meta);

  if (result.citations?.length) {
    bubble.append(createCitationSection(result.citations));
  }

  const actions = document.createElement("div");
  actions.className = "message-actions";
  const feedback = document.createElement("div");
  feedback.className = "feedback-group";
  feedback.innerHTML = `
    <span class="feedback-label">这个回答有帮助吗？</span>
    <button class="feedback-button" type="button" data-feedback="up" aria-label="回答有帮助">👍</button>
    <button class="feedback-button" type="button" data-feedback="down" aria-label="回答需要改进">👎</button>
    <span class="feedback-state" aria-live="polite"></span>
  `;
  const time = document.createElement("span");
  time.className = "message-time";
  time.textContent = new Date().toLocaleTimeString("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
  });
  actions.append(feedback, time);
  bubble.append(actions);

  assistant.dataset.question = question;
  assistant.querySelectorAll(".citation-link").forEach((button) => {
    button.addEventListener("click", () => focusCitation(assistant, button.dataset.citation));
  });
  scrollToBottom();
}

function renderAnswerHTML(container, text) {
  const escaped = escapeHTML(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`(.+?)`/g, "<code>$1</code>")
    .replace(/\[(\d+)\]/g, '<button class="citation-link" type="button" data-citation="$1" aria-label="查看引用 $1">[$1]</button>');

  const lines = escaped.split(/\n+/).filter((line) => line.trim());
  if (!lines.length) {
    container.textContent = "没有返回内容。";
    return;
  }
  container.innerHTML = lines
    .map((line) => {
      const trimmed = line.trim();
      if (/^[-•]\s+/.test(trimmed)) {
        return `<p>• ${trimmed.replace(/^[-•]\s+/, "")}</p>`;
      }
      return `<p>${trimmed}</p>`;
    })
    .join("");
}

function createCitationSection(citations) {
  const section = document.createElement("section");
  section.className = "citation-section";
  section.dataset.testid = "citation-section";
  const heading = document.createElement("div");
  heading.className = "citation-heading";
  heading.textContent = `引用来源 · ${citations.length}`;
  section.append(heading);

  citations.forEach((citation) => {
    const details = document.createElement("details");
    details.className = "citation-card";
    details.dataset.citationId = String(citation.id);
    const summary = document.createElement("summary");
    summary.innerHTML = `
      <span class="citation-number">[${citation.id}]</span>
      <span class="citation-file"></span>
      <span class="citation-score">${Math.round((citation.score || 0) * 100)}% 相关</span>
    `;
    summary.querySelector(".citation-file").textContent =
      citation.page_label
        ? `${citation.file_name} · 第 ${citation.page_label} 页`
        : citation.file_name;
    const snippet = document.createElement("p");
    snippet.className = "citation-snippet";
    snippet.textContent = citation.snippet || "未提供原文片段";
    details.append(summary, snippet);
    section.append(details);
  });
  return section;
}

function focusCitation(assistant, citationId) {
  const target = assistant.querySelector(
    `.citation-card[data-citation-id="${citationId}"]`,
  );
  if (!target) return;
  target.open = true;
  target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  target.querySelector("summary")?.focus({ preventScroll: true });
}

function renderAssistantError(assistant, question, message) {
  assistant.dataset.state = "error";
  assistant.classList.add("is-error");
  const bubble = assistant.querySelector(".message-bubble");
  bubble.replaceChildren();
  const title = document.createElement("div");
  title.className = "answer-text";
  const strong = document.createElement("strong");
  strong.textContent = "这次没有完成回答";
  const paragraph = document.createElement("p");
  paragraph.textContent = message || "网络或 Agent 服务暂时不可用。";
  title.append(strong, paragraph);
  bubble.append(title);

  const actions = document.createElement("div");
  actions.className = "error-actions";
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "danger-button";
  retry.dataset.retryQuestion = question;
  retry.textContent = "重新尝试";
  const edit = document.createElement("button");
  edit.type = "button";
  edit.className = "danger-button";
  edit.dataset.editQuestion = question;
  edit.textContent = "修改问题";
  actions.append(retry, edit);
  bubble.append(actions);
}

function handleChatAction(event) {
  const feedback = event.target.closest("[data-feedback]");
  if (feedback) {
    const group = feedback.closest(".feedback-group");
    group.querySelectorAll("[data-feedback]").forEach((button) => {
      button.classList.toggle("is-selected", button === feedback);
    });
    group.querySelector(".feedback-state").textContent =
      feedback.dataset.feedback === "up" ? "已记录为有帮助" : "已记录，感谢反馈";
    const message = feedback.closest(".message");
    const key = `docqa-feedback:${state.sessionId}:${message?.dataset.question || ""}`;
    localStorage.setItem(key, feedback.dataset.feedback);
    return;
  }

  const retry = event.target.closest("[data-retry-question]");
  if (retry) {
    elements.questionInput.value = retry.dataset.retryQuestion || "";
    elements.questionInput.focus();
    autoResizeTextarea();
    updateSendState();
    elements.chatForm.requestSubmit();
    return;
  }

  const edit = event.target.closest("[data-edit-question]");
  if (edit) {
    elements.questionInput.value = edit.dataset.editQuestion || "";
    elements.questionInput.focus();
    autoResizeTextarea();
    updateSendState();
  }
}

function startNewSession() {
  if (state.busy) {
    showToast("请等待当前回答完成后再开始新对话。", "error");
    return;
  }
  state.sessionId = createSessionId();
  elements.chatLog.replaceChildren();
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.id = "empty-state";
  empty.innerHTML = `
    <div class="hero-orb" aria-hidden="true"><span></span></div>
    <span class="eyebrow">NEW CONVERSATION</span>
    <h2>开始一段新的文档对话</h2>
    <p>上一轮的上下文已清除，知识库和已索引文档保持不变。</p>
    <div class="suggestion-grid">
      <button class="suggestion" type="button" data-prompt="Workflows 如何编排 step？">
        <span class="suggestion-icon">↗</span>
        <span><strong>理解 Workflow</strong><small>Workflows 如何编排 step？</small></span>
      </button>
      <button class="suggestion" type="button" data-prompt="检索不到证据时会发生什么？">
        <span class="suggestion-icon">◇</span>
        <span><strong>了解拒答机制</strong><small>检索不到证据时会发生什么？</small></span>
      </button>
      <button class="suggestion" type="button" data-prompt="这个项目为什么使用句子窗口检索？">
        <span class="suggestion-icon">⌕</span>
        <span><strong>查看检索设计</strong><small>为什么使用句子窗口检索？</small></span>
      </button>
    </div>
  `;
  empty.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      elements.questionInput.value = button.dataset.prompt || "";
      elements.questionInput.focus();
      autoResizeTextarea();
      updateSendState();
    });
  });
  elements.chatLog.append(empty);
  elements.emptyState = empty;
  elements.questionInput.focus();
  showToast("已开始新对话");
}

function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  elements.toastRegion.append(toast);
  window.setTimeout(() => toast.remove(), 4200);
}

function scrollToBottom() {
  window.requestAnimationFrame(() => {
    elements.chatLog.scrollTop = elements.chatLog.scrollHeight;
  });
}

function formatDuration(milliseconds) {
  if (!milliseconds) return "不足 1 秒";
  return milliseconds < 1000
    ? `${milliseconds} ms`
    : `${(milliseconds / 1000).toFixed(1)} 秒`;
}

function escapeHTML(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

init();
