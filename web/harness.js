const STORAGE_KEY = "docqa-harness-sessions-v1";
const ACTIVE_KEY = "docqa-harness-active-v1";
const PREFS_KEY = "docqa-harness-prefs-v1";

const state = {
  sessions: [],
  activeSessionId: null,
  busy: false,
  health: null,
  strategy: "multi_query",
  showCitations: true,
  currentAssistantId: null,
};

const elements = {
  shell: document.querySelector("#app-shell"),
  toggleHistory: document.querySelector("#toggle-history"),
  toggleWorkspace: document.querySelector("#toggle-workspace"),
  closeWorkspace: document.querySelector("#close-workspace"),
  newSession: document.querySelector("#new-session"),
  historyList: document.querySelector("#history-list"),
  historySearch: document.querySelector("#history-search"),
  historyCount: document.querySelector("#history-count"),
  conversationTitle: document.querySelector("#conversation-title"),
  statusText: document.querySelector("#status-text"),
  statusDot: document.querySelector("#service-status .status-dot"),
  chatLog: document.querySelector("#chat-log"),
  chatForm: document.querySelector("#chat-form"),
  questionInput: document.querySelector("#question-input"),
  sendButton: document.querySelector("#send-button"),
  strategy: document.querySelector("#rag-strategy"),
  attachButton: document.querySelector("#attach-button"),
  citationsButton: document.querySelector("#toggle-citations"),
  fileInput: document.querySelector("#file-input"),
  uploadButton: document.querySelector("#upload-button"),
  documentCount: document.querySelector("#document-count"),
  chunkCount: document.querySelector("#chunk-count"),
  retrievalMode: document.querySelector("#retrieval-mode"),
  retrievalDetail: document.querySelector("#retrieval-detail"),
  llmMode: document.querySelector("#llm-mode"),
  pipelineStats: document.querySelector("#pipeline-stats"),
  documentList: document.querySelector("#document-list"),
  artifactList: document.querySelector("#artifact-list"),
  featureCount: document.querySelector("#feature-count"),
  featureList: document.querySelector("#feature-list"),
  filePreview: document.querySelector("#file-preview"),
  filePreviewTitle: document.querySelector("#file-preview-title"),
  filePreviewContent: document.querySelector("#file-preview-content"),
  artifactPreview: document.querySelector("#artifact-preview"),
  artifactPreviewTitle: document.querySelector("#artifact-preview-title"),
  artifactPreviewContent: document.querySelector("#artifact-preview-content"),
  backdrop: document.querySelector("#mobile-backdrop"),
  toastRegion: document.querySelector("#toast-region"),
};

const STRATEGY_LABELS = {
  standard: "标准 RAG",
  multi_query: "多查询 RAG",
  precise: "精准 RAG",
  native: "LlamaIndex 原生",
};

const MODE_LABELS = {
  "llm-grounded": "基于证据生成",
  "local-extractive": "本地抽取",
  "local-fallback": "本地降级",
  "llama-native": "LlamaIndex 原生",
  abstain: "证据不足 · 已拒答",
  error: "执行失败",
};

const PROGRESS_LABELS = {
  QueryPlanned: "已生成检索计划",
  RetrievedEvidence: "已召回文档证据",
  AnswerDrafted: "答案已生成，正在校验引用",
  NoEvidenceFound: "未找到可靠证据",
  native_query: "LlamaIndex Query Engine 已完成",
};

init();

function init() {
  state.sessions = loadJSON(STORAGE_KEY, []);
  state.activeSessionId = localStorage.getItem(ACTIVE_KEY);
  const prefs = loadJSON(PREFS_KEY, {});
  state.strategy = prefs.strategy || "multi_query";
  state.showCitations = prefs.showCitations !== false;
  elements.strategy.value = state.strategy;
  updateCitationButton();
  ensureActiveSession();
  bindEvents();
  renderHistory();
  renderActiveSession();
  updateSendState();
  loadHealth();
  initializePaneState();
}

function bindEvents() {
  elements.toggleHistory.addEventListener("click", () => togglePane("left"));
  elements.toggleWorkspace.addEventListener("click", () => togglePane("right"));
  elements.closeWorkspace.addEventListener("click", () => closePane("right"));
  elements.newSession.addEventListener("click", createNewSession);
  elements.historySearch.addEventListener("input", renderHistory);
  elements.historyList.addEventListener("click", handleHistoryClick);
  elements.chatForm.addEventListener("submit", submitQuestion);
  elements.questionInput.addEventListener("input", () => {
    autoResize();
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
    savePrefs();
  });
  elements.attachButton.addEventListener("click", () => elements.fileInput.click());
  elements.uploadButton.addEventListener("click", () => elements.fileInput.click());
  elements.fileInput.addEventListener("change", () => uploadSelectedFiles());
  elements.citationsButton.addEventListener("click", toggleCitations);
  document.querySelectorAll("[data-workspace-tab]").forEach((button) => {
    button.addEventListener("click", () => switchWorkspaceTab(button.dataset.workspaceTab));
  });
  document.querySelectorAll("[data-close-preview]").forEach((button) => {
    button.addEventListener("click", () => {
      button.closest(".workspace-preview").hidden = true;
    });
  });
  elements.documentList.addEventListener("click", handleFileClick);
  elements.artifactList.addEventListener("click", handleArtifactClick);
  elements.chatLog.addEventListener("click", handleChatClick);
  elements.chatLog.addEventListener("click", handleSuggestionClick);
  elements.backdrop.addEventListener("click", closeMobilePanes);
  window.addEventListener("resize", closeMobilePanes);
}

function initializePaneState() {
  if (window.innerWidth <= 820) {
    elements.shell.classList.add("left-collapsed", "right-collapsed");
  }
}

function loadJSON(key, fallback) {
  try {
    const value = localStorage.getItem(key);
    return value ? JSON.parse(value) : fallback;
  } catch {
    return fallback;
  }
}

function saveSessions() {
  state.sessions = state.sessions.slice(0, 60);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.sessions));
  localStorage.setItem(ACTIVE_KEY, state.activeSessionId || "");
}

function savePrefs() {
  localStorage.setItem(PREFS_KEY, JSON.stringify({
    strategy: state.strategy,
    showCitations: state.showCitations,
  }));
}

function activeSession() {
  return state.sessions.find((session) => session.id === state.activeSessionId);
}

function ensureActiveSession() {
  let session = activeSession();
  if (!session) {
    session = makeSession();
    state.sessions.unshift(session);
    state.activeSessionId = session.id;
    saveSessions();
  }
  return session;
}

function makeSession() {
  const now = Date.now();
  return {
    id: `session-${now}-${Math.random().toString(36).slice(2, 7)}`,
    title: "新对话",
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

function createNewSession() {
  if (state.busy) {
    toast("请等待当前回答完成。", "error");
    return;
  }
  const current = activeSession();
  if (current && current.messages.length === 0) {
    elements.questionInput.focus();
    return;
  }
  const session = makeSession();
  state.sessions.unshift(session);
  state.activeSessionId = session.id;
  saveSessions();
  renderHistory();
  renderActiveSession();
  closeMobilePanes();
  elements.questionInput.focus();
}

function renderHistory() {
  const query = elements.historySearch.value.trim().toLowerCase();
  const sessions = state.sessions.filter((session) =>
    session.title.toLowerCase().includes(query),
  );
  elements.historyCount.textContent = `${state.sessions.length} 个会话`;
  if (!sessions.length) {
    elements.historyList.innerHTML = '<div class="history-empty">没有匹配的会话</div>';
    return;
  }

  const groups = new Map();
  sessions.forEach((session) => {
    const label = historyGroup(session.updatedAt);
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(session);
  });

  const fragment = document.createDocumentFragment();
  groups.forEach((items, label) => {
    const groupTitle = document.createElement("div");
    groupTitle.className = "history-group-label";
    groupTitle.textContent = label;
    fragment.append(groupTitle);
    items.forEach((session) => fragment.append(createHistoryItem(session)));
  });
  elements.historyList.replaceChildren(fragment);
}

function historyGroup(timestamp) {
  const date = new Date(timestamp);
  const now = new Date();
  if (date.toDateString() === now.toDateString()) return "今天";
  const yesterday = new Date(now);
  yesterday.setDate(now.getDate() - 1);
  if (date.toDateString() === yesterday.toDateString()) return "昨天";
  return "更早";
}

function createHistoryItem(session) {
  const item = document.createElement("div");
  item.className = "history-item";
  item.dataset.sessionId = session.id;
  if (session.id === state.activeSessionId) item.classList.add("is-active");

  const select = document.createElement("button");
  select.type = "button";
  select.className = "history-select";
  select.dataset.selectSession = session.id;
  const title = document.createElement("span");
  title.className = "history-title";
  title.textContent = session.title;
  const meta = document.createElement("span");
  meta.className = "history-meta";
  meta.textContent = `${session.messages.filter((message) => message.role === "assistant").length} 轮 · ${formatTime(session.updatedAt)}`;
  select.append(title, meta);

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "history-delete";
  remove.dataset.deleteSession = session.id;
  remove.title = "删除会话";
  remove.setAttribute("aria-label", "删除会话");
  remove.textContent = "×";
  item.append(select, remove);
  return item;
}

function handleHistoryClick(event) {
  const select = event.target.closest("[data-select-session]");
  if (select) {
    if (state.busy) {
      toast("当前回答完成后再切换会话。", "error");
      return;
    }
    state.activeSessionId = select.dataset.selectSession;
    saveSessions();
    renderHistory();
    renderActiveSession();
    closeMobilePanes();
    return;
  }
  const remove = event.target.closest("[data-delete-session]");
  if (remove) {
    deleteSession(remove.dataset.deleteSession);
  }
}

function deleteSession(sessionId) {
  if (state.busy) {
    toast("当前回答完成后再删除会话。", "error");
    return;
  }
  state.sessions = state.sessions.filter((session) => session.id !== sessionId);
  if (state.activeSessionId === sessionId) {
    state.activeSessionId = state.sessions[0]?.id || null;
    ensureActiveSession();
  }
  saveSessions();
  renderHistory();
  renderActiveSession();
}

function renderActiveSession() {
  const session = ensureActiveSession();
  elements.conversationTitle.textContent = session.title;
  elements.chatLog.replaceChildren();
  if (!session.messages.length) {
    elements.chatLog.append(createWelcomeState());
  } else {
    session.messages.forEach((message) => {
      elements.chatLog.append(renderMessage(message));
    });
  }
  renderArtifacts();
  renderHistory();
  scrollToBottom();
}

function createWelcomeState() {
  const section = document.createElement("section");
  section.className = "welcome-state";
  section.id = "empty-state";
  section.innerHTML = `
    <div class="welcome-icon" aria-hidden="true"><span></span></div>
    <span class="eyebrow">DOCUMENT INTELLIGENCE</span>
    <h1>从文档出发，回答有据可查</h1>
    <p>上传资料后直接提问。Agent 会展示检索进度、引用来源和 Workflow 执行路径。</p>
    <div class="suggestion-list">
      <button type="button" data-prompt="请总结这个项目的主要设计。">
        <span class="suggestion-symbol">↗</span>
        <span><strong>总结项目设计</strong><small>请总结这个项目的主要设计。</small></span>
      </button>
      <button type="button" data-prompt="Workflows 中 step 通过什么对象衔接？">
        <span class="suggestion-symbol">◇</span>
        <span><strong>理解 Workflow</strong><small>Workflows 中 step 通过什么对象衔接？</small></span>
      </button>
      <button type="button" data-prompt="检索不到证据时会发生什么？">
        <span class="suggestion-symbol">⌕</span>
        <span><strong>检查可信回答</strong><small>检索不到证据时会发生什么？</small></span>
      </button>
    </div>
  `;
  return section;
}

function renderMessage(message) {
  if (message.role === "user") {
    return createUserMessage(message.content);
  }
  return createAssistantMessage(message);
}

function createUserMessage(content) {
  const article = document.createElement("article");
  article.className = "message user";
  article.dataset.testid = "user-message";
  article.innerHTML = `
    <div class="message-content">
      <div class="message-label">你</div>
      <div class="message-bubble"><div class="answer-text"></div></div>
    </div>
  `;
  article.querySelector(".answer-text").textContent = content;
  return article;
}

function createAssistantMessage(message = null) {
  const article = document.createElement("article");
  article.className = "message assistant";
  article.dataset.testid = "assistant-message";
  article.dataset.state = message?.state || "loading";
  article.dataset.strategy = message?.strategy || state.strategy;
  article.innerHTML = `
    <div class="message-avatar" aria-hidden="true">知</div>
    <div class="message-content">
      <div class="message-label">知问 Agent</div>
      <div class="message-bubble"></div>
    </div>
  `;
  const bubble = article.querySelector(".message-bubble");
  if (!message) {
    const progress = document.createElement("div");
    progress.className = "progress-zone";
    progress.dataset.testid = "progress-zone";
    progress.innerHTML = `
      <div class="progress-step is-active">
        正在分析问题并检索文档
        <span class="typing-dots" aria-hidden="true"><i></i><i></i><i></i></span>
      </div>
    `;
    bubble.append(progress);
    return article;
  }
  populateAssistantBubble(article, message);
  return article;
}

function populateAssistantBubble(article, message) {
  const bubble = article.querySelector(".message-bubble");
  bubble.replaceChildren();
  const answer = document.createElement("div");
  answer.className = "answer-text";
  answer.dataset.testid = "answer-text";
  renderAnswerHTML(answer, message.content || "");
  bubble.append(answer);

  const meta = document.createElement("div");
  meta.className = "answer-meta";
  meta.append(
    createChip(MODE_LABELS[message.mode] || message.mode),
    createChip(STRATEGY_LABELS[message.strategy] || message.strategy),
  );
  if (message.diagnostics?.native_engine) {
    meta.append(createChip(message.diagnostics.native_engine));
  }
  if (message.elapsedMs) meta.append(createChip(`耗时 ${formatDuration(message.elapsedMs)}`));
  bubble.append(meta);

  if (state.showCitations && message.citations?.length) {
    bubble.append(createCitationSection(message.citations));
  }

  const actions = document.createElement("div");
  actions.className = "message-actions";
  actions.innerHTML = `
    <div class="feedback-group">
      <span class="feedback-label">有帮助吗？</span>
      <button class="feedback-button" type="button" data-feedback="up" aria-label="回答有帮助">👍</button>
      <button class="feedback-button" type="button" data-feedback="down" aria-label="回答需要改进">👎</button>
      <span class="feedback-state" aria-live="polite"></span>
    </div>
  `;
  const time = document.createElement("span");
  time.className = "message-time";
  time.textContent = formatTime(message.createdAt);
  actions.append(time);
  bubble.append(actions);
}

function createChip(text) {
  const chip = document.createElement("span");
  chip.className = "meta-chip";
  chip.textContent = text;
  return chip;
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
    details.innerHTML = `
      <summary>
        <span class="citation-number">[${citation.id}]</span>
        <span class="citation-file"></span>
        <span class="citation-score">${Math.round((citation.score || 0) * 100)}%</span>
      </summary>
      <p class="citation-snippet"></p>
    `;
    details.querySelector(".citation-file").textContent = citation.page_label
      ? `${citation.file_name} · 第 ${citation.page_label} 页`
      : citation.file_name;
    details.querySelector(".citation-snippet").textContent =
      citation.snippet || "未提供原文片段";
    section.append(details);
  });
  return section;
}

function renderAnswerHTML(container, value) {
  const escaped = escapeHTML(value)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`(.+?)`/g, "<code>$1</code>")
    .replace(/\[(\d+)\]/g, '<button class="citation-link" type="button" data-citation="$1">[$1]</button>');
  container.innerHTML = escaped
    .split(/\n+/)
    .filter((line) => line.trim())
    .map((line) => `<p>${line.trim()}</p>`)
    .join("");
}

function autoResize() {
  elements.questionInput.style.height = "auto";
  elements.questionInput.style.height = `${Math.min(elements.questionInput.scrollHeight, 160)}px`;
}

function updateSendState() {
  elements.sendButton.disabled = state.busy || !elements.questionInput.value.trim();
}

async function submitQuestion(event) {
  event.preventDefault();
  const question = elements.questionInput.value.trim();
  if (!question || state.busy) return;
  const session = ensureActiveSession();
  state.busy = true;
  elements.questionInput.value = "";
  elements.strategy.disabled = true;
  autoResize();
  updateSendState();
  document.querySelector("#empty-state")?.remove();

  const userMessage = {
    id: `message-${Date.now()}`,
    role: "user",
    content: question,
    createdAt: Date.now(),
  };
  session.messages.push(userMessage);
  if (session.title === "新对话") session.title = shortenTitle(question);
  session.updatedAt = Date.now();
  elements.conversationTitle.textContent = session.title;
  elements.chatLog.append(createUserMessage(question));

  const pending = createAssistantMessage();
  elements.chatLog.append(pending);
  scrollToBottom();

  try {
    const result = await streamAnswer(question, pending);
    const assistant = {
      id: `message-${Date.now()}-assistant`,
      role: "assistant",
      content: result.answer || "",
      mode: result.mode || "llm-grounded",
      strategy: result.strategy || state.strategy,
      citations: result.citations || [],
      diagnostics: result.diagnostics || {},
      elapsedMs: result.elapsed_ms || 0,
      state: result.mode === "abstain" ? "abstain" : "complete",
      question,
      createdAt: Date.now(),
    };
    session.messages.push(assistant);
    pending.dataset.state = assistant.state;
    pending.dataset.strategy = assistant.strategy;
    populateAssistantBubble(pending, assistant);
  } catch (error) {
    const message = {
      id: `message-${Date.now()}-error`,
      role: "assistant",
      content: `这次没有完成回答：${error.message}`,
      mode: "error",
      strategy: state.strategy,
      state: "error",
      question,
      createdAt: Date.now(),
    };
    session.messages.push(message);
    pending.dataset.state = "error";
    pending.classList.add("is-error");
    populateErrorMessage(pending, message);
  } finally {
    session.updatedAt = Date.now();
    state.busy = false;
    elements.strategy.disabled = false;
    saveSessions();
    renderHistory();
    renderArtifacts();
    updateSendState();
    elements.questionInput.focus();
    scrollToBottom();
  }
}

function populateErrorMessage(article, message) {
  const bubble = article.querySelector(".message-bubble");
  bubble.replaceChildren();
  const text = document.createElement("div");
  text.className = "answer-text";
  text.textContent = "这次没有完成回答。";
  const detail = document.createElement("p");
  detail.textContent = message.content;
  text.append(detail);
  const actions = document.createElement("div");
  actions.className = "error-actions";
  actions.innerHTML = `
    <button class="error-button" type="button" data-retry-question>重新尝试</button>
    <button class="error-button" type="button" data-edit-question>修改问题</button>
  `;
  actions.dataset.question = message.question;
  bubble.append(text, actions);
}

async function streamAnswer(question, article) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 100000);
  const response = await fetch("/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      session_id: state.activeSessionId,
      strategy: state.strategy,
    }),
    signal: controller.signal,
  });
  if (!response.ok || !response.body) {
    clearTimeout(timeout);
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
      const parsed = consumeSSE(buffer);
      buffer = parsed.remaining;
      parsed.messages.forEach((item) => {
        if (item.event === "completed") finalResult = item.data?.data;
        if (item.event === "error") {
          throw new Error(item.data?.data?.message || "Agent 执行失败");
        }
        updateProgress(item, article);
      });
      if (done) break;
    }
  } finally {
    clearTimeout(timeout);
    reader.releaseLock();
  }
  if (!finalResult) throw new Error("Agent 没有返回完整结果。");
  return finalResult;
}

function consumeSSE(buffer) {
  const messages = [];
  let boundary = buffer.indexOf("\n\n");
  while (boundary >= 0) {
    const raw = buffer.slice(0, boundary);
    buffer = buffer.slice(boundary + 2);
    const event = raw.match(/^event:\s*(.+)$/m)?.[1]?.trim();
    const data = raw
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (event && data) {
      try {
        messages.push({ event, data: JSON.parse(data) });
      } catch {
        // Ignore partial SSE frames.
      }
    }
    boundary = buffer.indexOf("\n\n");
  }
  return { messages, remaining: buffer };
}

function updateProgress(item, article) {
  const type = item.data?.event_type;
  if (!type || type === "WorkflowCompleted") return;
  const progress = article.querySelector(".progress-zone");
  if (!progress) return;
  let text = item.data?.data?.message || PROGRESS_LABELS[type] || type;
  if (type === "QueryPlanned") {
    text = `检索计划：${item.data.data?.retrieval_query || "已生成"}`;
  }
  if (type === "RetrievedEvidence") {
    text = `已召回 ${item.data.data?.evidence?.length || 0} 条证据`;
  }
  const row = document.createElement("div");
  row.className = "progress-step";
  row.textContent = text;
  progress.append(row);
  while (progress.children.length > 3) progress.firstElementChild.remove();
  scrollToBottom();
}

function handleSuggestionClick(event) {
  const suggestion = event.target.closest("[data-prompt]");
  if (!suggestion) return;
  elements.questionInput.value = suggestion.dataset.prompt;
  elements.questionInput.focus();
  autoResize();
  updateSendState();
}

function handleChatClick(event) {
  const citation = event.target.closest("[data-citation]");
  if (citation) {
    const card = citation.closest(".message").querySelector(
      `.citation-card[data-citation-id="${citation.dataset.citation}"]`,
    );
    if (card) {
      card.open = true;
      switchWorkspaceTab("artifacts");
    }
    return;
  }
  const feedback = event.target.closest("[data-feedback]");
  if (feedback) {
    const group = feedback.closest(".feedback-group");
    group.querySelectorAll("[data-feedback]").forEach((button) => {
      button.classList.toggle("is-selected", button === feedback);
    });
    group.querySelector(".feedback-state").textContent = "已记录";
    return;
  }
  const retry = event.target.closest("[data-retry-question]");
  if (retry) {
    elements.questionInput.value = retry.closest(".error-actions").dataset.question || "";
    elements.questionInput.focus();
    autoResize();
    updateSendState();
    elements.chatForm.requestSubmit();
    return;
  }
  const edit = event.target.closest("[data-edit-question]");
  if (edit) {
    elements.questionInput.value = edit.closest(".error-actions").dataset.question || "";
    elements.questionInput.focus();
    autoResize();
    updateSendState();
  }
}

async function loadHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("知识库不可用");
    const health = await response.json();
    state.health = health;
    renderHealth(health);
  } catch (error) {
    elements.statusDot.classList.add("is-error");
    elements.statusText.textContent = "连接失败";
    toast(error.message, "error");
  }
}

function renderHealth(health) {
  elements.statusDot.classList.remove("is-loading", "is-error");
  elements.statusText.textContent = health.ready ? `${health.documents} 份文档` : "知识库为空";
  elements.documentCount.textContent = String(health.documents ?? 0);
  elements.chunkCount.textContent = String(health.chunks ?? 0);
  elements.retrievalMode.textContent = health.ready ? "就绪" : "待上传";
  elements.retrievalDetail.textContent = health.retrieval_mode || "—";
  elements.llmMode.textContent = (health.llm_mode || "—").replace("openai-compatible:", "");
  const stats = health.pipeline_stats || {};
  elements.pipelineStats.textContent =
    stats.pipeline_nodes
      ? `${stats.pipeline_nodes} 节点 / ${stats.cache_entries || 0} 缓存`
      : "—";
  renderFiles(health.files || []);
  renderCapabilities(health.features || []);
}

function renderFiles(files) {
  if (!files.length) {
    elements.documentList.innerHTML = '<p class="workspace-empty">尚未上传文档</p>';
    return;
  }
  elements.documentList.replaceChildren(
    ...files.map((file) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "file-item";
      button.dataset.fileName = file;
      button.innerHTML = `
        <span class="file-icon">DOC</span>
        <span class="file-copy"><strong></strong><small>点击预览</small></span>
      `;
      button.querySelector("strong").textContent = file;
      return button;
    }),
  );
}

function renderCapabilities(features) {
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
}

async function uploadSelectedFiles() {
  const files = Array.from(elements.fileInput.files || []);
  if (!files.length) return;
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  elements.uploadButton.disabled = true;
  elements.uploadButton.textContent = "正在建立索引…";
  try {
    const response = await fetch("/documents", { method: "POST", body: form });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || "上传失败");
    }
    const result = await response.json();
    renderHealth({ ...state.health, ...result });
    toast(`已索引 ${result.ingested_files.join("、")}`);
    switchWorkspaceTab("files");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    elements.fileInput.value = "";
    elements.uploadButton.disabled = false;
    elements.uploadButton.textContent = "上传并建立索引";
  }
}

async function handleFileClick(event) {
  const button = event.target.closest("[data-file-name]");
  if (!button) return;
  const fileName = button.dataset.fileName;
  elements.filePreview.hidden = false;
  elements.filePreviewTitle.textContent = fileName;
  elements.filePreviewContent.textContent = "正在读取…";
  try {
    const response = await fetch(`/documents/preview/${encodeURIComponent(fileName)}`);
    if (!response.ok) throw new Error("无法读取文档");
    const preview = await response.json();
    elements.filePreviewContent.textContent =
      preview.content + (preview.truncated ? "\n\n[内容已截断]" : "");
  } catch (error) {
    elements.filePreviewContent.textContent = error.message;
  }
}

function renderArtifacts() {
  const session = activeSession();
  const artifacts = (session?.messages || []).filter(
    (message) => message.role === "assistant",
  );
  if (!artifacts.length) {
    elements.artifactList.innerHTML =
      '<p class="workspace-empty">回答完成后会生成可预览产物</p>';
    return;
  }
  elements.artifactList.replaceChildren(
    ...artifacts.reverse().map((message, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "artifact-item";
      button.dataset.artifactId = message.id;
      button.innerHTML = `
        <span class="artifact-icon">AI</span>
        <span class="artifact-copy"><strong></strong><small></small></span>
      `;
      button.querySelector("strong").textContent =
        message.question || `回答产物 ${index + 1}`;
      button.querySelector("small").textContent =
        `${STRATEGY_LABELS[message.strategy] || message.strategy} · ${formatTime(message.createdAt)}`;
      return button;
    }),
  );
}

function handleArtifactClick(event) {
  const button = event.target.closest("[data-artifact-id]");
  if (!button) return;
  const message = activeSession().messages.find(
    (item) => item.id === button.dataset.artifactId,
  );
  if (!message) return;
  elements.artifactPreview.hidden = false;
  elements.artifactPreviewTitle.textContent = message.question || "回答产物";
  elements.artifactPreviewContent.replaceChildren();
  const answer = document.createElement("div");
  answer.className = "answer-text";
  renderAnswerHTML(answer, message.content);
  elements.artifactPreviewContent.append(answer);
  if (message.citations?.length) {
    elements.artifactPreviewContent.append(createCitationSection(message.citations));
  }
}

function switchWorkspaceTab(tab) {
  document.querySelectorAll("[data-workspace-tab]").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.workspaceTab === tab);
  });
  document.querySelectorAll("[data-workspace-panel]").forEach((panel) => {
    panel.classList.toggle("is-active", panel.dataset.workspacePanel === tab);
  });
  if (window.innerWidth <= 820) openPane("right");
}

function toggleCitations() {
  state.showCitations = !state.showCitations;
  updateCitationButton();
  savePrefs();
  renderActiveSession();
}

function updateCitationButton() {
  elements.citationsButton.classList.toggle("is-active", state.showCitations);
  elements.citationsButton.setAttribute("aria-pressed", String(state.showCitations));
}

function togglePane(side) {
  const className = side === "left" ? "left-collapsed" : "right-collapsed";
  elements.shell.classList.toggle(className);
  updateBackdrop();
}

function openPane(side) {
  const className = side === "left" ? "left-collapsed" : "right-collapsed";
  elements.shell.classList.remove(className);
  updateBackdrop();
}

function closePane(side) {
  const className = side === "left" ? "left-collapsed" : "right-collapsed";
  elements.shell.classList.add(className);
  updateBackdrop();
}

function updateBackdrop() {
  if (window.innerWidth > 820) {
    elements.backdrop.classList.remove("is-visible");
    return;
  }
  const mobilePaneOpen =
    !elements.shell.classList.contains("left-collapsed") ||
    !elements.shell.classList.contains("right-collapsed");
  elements.backdrop.classList.toggle("is-visible", mobilePaneOpen);
}

function closeMobilePanes() {
  if (window.innerWidth <= 820) {
    elements.shell.classList.add("left-collapsed", "right-collapsed");
  }
  updateBackdrop();
}

function toast(message, type = "info") {
  const node = document.createElement("div");
  node.className = `toast ${type}`;
  node.textContent = message;
  elements.toastRegion.append(node);
  setTimeout(() => node.remove(), 4200);
}

function scrollToBottom() {
  requestAnimationFrame(() => {
    elements.chatLog.scrollTop = elements.chatLog.scrollHeight;
  });
}

function shortenTitle(text) {
  return text.length > 24 ? `${text.slice(0, 24)}…` : text;
}

function formatTime(timestamp) {
  return new Date(timestamp || Date.now()).toLocaleTimeString("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatDuration(milliseconds) {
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
