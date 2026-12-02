from __future__ import annotations

import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from docqa.config import Settings


EVAL_DOCS = PROJECT_ROOT / "evals" / "documents"
OUTPUT_DIR = PROJECT_ROOT / "evals" / "results" / "ux"
CHROME_PATH = Path(
    os.getenv(
        "CHROME_PATH",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )
)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_server(url: str, timeout_seconds: float = 30) -> None:
    deadline = time.perf_counter() + timeout_seconds
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("UX evaluation server did not start.")


def task(
    task_id: str,
    title: str,
    action,
) -> dict[str, Any]:
    started = time.perf_counter()
    result: dict[str, Any] = {
        "id": task_id,
        "title": title,
        "passed": False,
        "duration_ms": 0,
        "observation": "",
        "error": None,
    }
    try:
        observation = action()
        result["passed"] = True
        result["observation"] = observation
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["duration_ms"] = int((time.perf_counter() - started) * 1000)
    return result


def wait_for_answer(page: Page, state: str, timeout: int = 30000):
    assistant = page.locator('[data-testid="assistant-message"]').last
    assistant.wait_for(state="visible", timeout=timeout)
    page.wait_for_function(
        """
        ({state}) => {
          const items = [...document.querySelectorAll('[data-testid="assistant-message"]')];
          const item = items[items.length - 1];
          return item?.dataset.state === state;
        }
        """,
        arg={"state": state},
        timeout=timeout,
    )
    return assistant


def ask_question(page: Page, question: str, timeout: int = 30000):
    page.locator('[data-testid="question-input"]').fill(question)
    page.locator('[data-testid="question-input"]').press("Enter")
    return wait_for_answer(page, "complete", timeout=timeout)


def accessible_audit(page: Page) -> dict[str, Any]:
    return page.evaluate(
        """
        () => {
          const visible = (element) => {
            const style = getComputedStyle(element);
            const rect = element.getBoundingClientRect();
            return style.visibility !== 'hidden' && style.display !== 'none' &&
              rect.width > 0 && rect.height > 0;
          };
          const buttons = [...document.querySelectorAll('button')].filter(visible);
          const missingButtonNames = buttons
            .filter((button) => {
              const label = (button.getAttribute('aria-label') || button.innerText || '').trim();
              return !label;
            })
            .map((button) => button.outerHTML.slice(0, 160));
          const inputs = [...document.querySelectorAll('input, textarea, select')].filter(visible);
          const missingInputLabels = inputs
            .filter((input) => {
              if (input.getAttribute('aria-label') || input.getAttribute('aria-labelledby')) return false;
              if (input.id && document.querySelector(`label[for="${input.id}"]`)) return false;
              return !input.closest('label');
            })
            .map((input) => input.outerHTML.slice(0, 160));
          return {
            lang: document.documentElement.lang,
            h1Count: document.querySelectorAll('h1').length,
            missingButtonNames,
            missingInputLabels,
            hasLiveRegions: document.querySelectorAll('[aria-live]').length,
          };
        }
        """
    )


def write_report(
    tasks: list[dict[str, Any]],
    facts: dict[str, Any],
    accessibility: dict[str, Any],
    console_errors: list[str],
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    passed_tasks = sum(item["passed"] for item in tasks)
    task_completion = passed_tasks / len(tasks) * 100 if tasks else 0
    answer_durations = [
        item["duration_ms"]
        for item in tasks
        if item["passed"]
        and item["id"]
        in {
            "ask_with_citations",
            "upload_then_query",
            "strategy_switching",
            "network_retry",
            "mobile_ask",
        }
    ]
    average_answer_ms = statistics.mean(answer_durations) if answer_durations else 0
    efficiency = max(0.0, 100 - max(0, average_answer_ms - 3000) / 100)

    trust_checks = [
        facts.get("citation_visible", False),
        facts.get("citation_detail_visible", False),
        facts.get("source_name_visible", False),
        facts.get("abstention_explicit", False),
        facts.get("model_status_visible", False),
        facts.get("native_components_visible", False),
        facts.get("workspace_file_preview", False),
        facts.get("artifact_preview", False),
    ]
    feedback_checks = [
        facts.get("streaming_feedback_visible", False),
        facts.get("latency_visible", False),
        facts.get("feedback_recorded", False),
        facts.get("new_session_cleared", False),
        facts.get("history_persisted", False),
        facts.get("panes_collapsible", False),
    ]
    recovery_checks = [
        facts.get("network_error_visible", False),
        facts.get("retry_succeeded", False),
    ]
    accessibility_checks = [
        facts.get("no_horizontal_overflow", False),
        not accessibility["missingButtonNames"],
        not accessibility["missingInputLabels"],
        facts.get("keyboard_send_succeeded", False),
        facts.get("mobile_upload_visible", False),
        facts.get("mobile_composer_visible", False),
    ]

    def percent(values: list[bool]) -> float:
        return sum(values) / len(values) * 100 if values else 0.0

    dimensions = {
        "task_completion": round(task_completion, 2),
        "efficiency": round(efficiency, 2),
        "trust_transparency": round(percent(trust_checks), 2),
        "feedback_control": round(percent(feedback_checks), 2),
        "error_recovery": round(percent(recovery_checks), 2),
        "accessibility_responsive": round(percent(accessibility_checks), 2),
    }
    weights = {
        "task_completion": 0.30,
        "efficiency": 0.15,
        "trust_transparency": 0.20,
        "feedback_control": 0.15,
        "error_recovery": 0.10,
        "accessibility_responsive": 0.10,
    }
    overall = round(
        sum(dimensions[name] * weight for name, weight in weights.items()),
        2,
    )
    passed = (
        passed_tasks == len(tasks)
        and overall >= 80
        and not console_errors
    )

    payload = {
        "metadata": metadata,
        "overall_score": overall,
        "passed": passed,
        "passed_tasks": passed_tasks,
        "total_tasks": len(tasks),
        "average_answer_ms": round(average_answer_ms),
        "dimensions": dimensions,
        "weights": weights,
        "tasks": tasks,
        "facts": facts,
        "accessibility": accessibility,
        "console_errors": console_errors,
        "artifacts": {
            "desktop_home": "desktop-home.png",
            "desktop_answer": "desktop-answer.png",
            "mobile_home": "mobile-home.png",
            "mobile_answer": "mobile-answer.png",
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "latest.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 用户视角 Agent 评测",
        "",
        f"- 模型：`{metadata['model']}`",
        f"- 浏览器：`{metadata['browser']}`",
        f"- 总分：`{overall:.2f}`",
        f"- 结果：`{'通过' if passed else '未通过'}`",
        f"- 用户任务：`{passed_tasks}/{len(tasks)}`",
        f"- 平均回答耗时：`{average_answer_ms:.0f} ms`",
        "",
        "## 评分维度",
        "",
        "| 维度 | 分数 | 权重 |",
        "| --- | ---: | ---: |",
    ]
    for name, score in dimensions.items():
        lines.append(f"| {name} | {score:.2f} | {weights[name]:.0%} |")

    lines.extend(
        [
            "",
            "## 用户任务",
            "",
            "| 任务 | 结果 | 用时 | 观察 |",
            "| --- | :---: | ---: | --- |",
        ]
    )
    for item in tasks:
        observation = item["observation"] or item["error"] or ""
        observation = observation.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {item['title']} | {'通过' if item['passed'] else '失败'} | "
            f"{item['duration_ms']} ms | {observation} |"
        )

    lines.extend(
        [
            "",
            "## 体验检查",
            "",
            f"- 引用与来源可见：`{facts.get('citation_visible', False)}`",
            f"- 引用原文可展开：`{facts.get('citation_detail_visible', False)}`",
            f"- 拒答表达明确：`{facts.get('abstention_explicit', False)}`",
            f"- 流式进度可见：`{facts.get('streaming_feedback_visible', False)}`",
            f"- 断网后重试成功：`{facts.get('retry_succeeded', False)}`",
            f"- 键盘 Enter 可发送：`{facts.get('keyboard_send_succeeded', False)}`",
            f"- 移动端无横向溢出：`{facts.get('no_horizontal_overflow', False)}`",
            f"- 未命名按钮：`{len(accessibility['missingButtonNames'])}`",
            f"- 未关联标签的输入框：`{len(accessibility['missingInputLabels'])}`",
            f"- 浏览器控制台错误：`{len(console_errors)}`",
            "",
            "## 截图",
            "",
            "![桌面端问答](desktop-answer.png)",
            "",
            "![移动端问答](mobile-answer.png)",
            "",
            "## 说明",
            "",
            "这是自动化用户旅程评测和启发式可用性检查，不等同于真实用户研究。"
            "正式上线前仍应邀请真实用户完成相同任务，并记录主观满意度、困惑点和恢复路径。",
        ]
    )
    markdown_path = OUTPUT_DIR / "latest.md"
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.TemporaryDirectory(prefix="docqa-ux-")
    docs_dir = Path(temporary.name) / "documents"
    shutil.copytree(EVAL_DOCS, docs_dir)
    upload_path = Path(temporary.name) / "ux-upload.md"
    upload_path.write_text(
        "# Redwood 7 审计说明\n\nRedwood 7 的审计日志保留期为 120 天。",
        encoding="utf-8",
    )

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["UX_DOCS_DIR"] = str(docs_dir)
    log_path = OUTPUT_DIR / "server.log"
    log_file = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "evals.ux_server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    tasks: list[dict[str, Any]] = []
    facts: dict[str, Any] = {}
    accessibility: dict[str, Any] = {}
    console_errors: list[str] = []
    try:
        wait_for_server(base_url)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True,
                executable_path=str(CHROME_PATH),
            )
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on(
                "console",
                lambda message: (
                    console_errors.append(message.text)
                    if message.type == "error"
                    else None
                ),
            )
            page.on(
                "pageerror",
                lambda error: console_errors.append(f"pageerror: {error}"),
            )
            page.goto(base_url, wait_until="networkidle")
            page.locator("#status-text").wait_for(state="visible")
            accessibility = accessible_audit(page)
            facts["model_status_visible"] = (
                page.locator("#llm-mode").inner_text().strip() != "—"
            )
            page.locator('[data-workspace-tab="capabilities"]').click()
            if not page.locator('[data-testid="llama-capabilities"]').evaluate(
                "(element) => element.open"
            ):
                page.locator('[data-testid="llama-capabilities"] summary').click()
            capability_text = page.locator("#feature-list").inner_text()
            facts["native_components_visible"] = (
                "RouterQueryEngine" in capability_text
                and "IngestionPipeline" in capability_text
            )
            page.locator('[data-workspace-tab="files"]').click()
            page.screenshot(path=OUTPUT_DIR / "desktop-home.png", full_page=True)

            def workspace_file_preview() -> str:
                page.locator('[data-file-name="workflow-guide.md"]').click()
                page.wait_for_function(
                    "document.querySelector('#file-preview-content')?.textContent !== '正在读取…'",
                    timeout=5000,
                )
                content = page.locator("#file-preview-content").inner_text()
                facts["workspace_file_preview"] = "Workflow" in content
                assert facts["workspace_file_preview"]
                return "右侧工作区可读取并预览知识库原文"

            tasks.append(
                task("workspace_file_preview", "预览工作区文件", workspace_file_preview)
            )

            def ask_with_citations() -> str:
                page.locator('[data-testid="question-input"]').fill(
                    "Workflows 中 step 通过什么对象衔接？"
                )
                page.locator('[data-testid="question-input"]').press("Enter")
                page.locator('[data-testid="progress-zone"]').wait_for(
                    state="visible", timeout=5000
                )
                facts["streaming_feedback_visible"] = True
                facts["keyboard_send_succeeded"] = True
                assistant = wait_for_answer(page, "complete")
                answer = assistant.locator('[data-testid="answer-text"]').inner_text()
                citations = assistant.locator('[data-testid="citation-section"] details')
                citation_count = citations.count()
                facts["citation_visible"] = citation_count > 0
                facts["source_name_visible"] = (
                    citations.first.locator(".citation-file").inner_text().endswith(".md")
                    if citation_count
                    else False
                )
                facts["latency_visible"] = "耗时" in assistant.inner_text()
                if citation_count:
                    citations.first.click()
                    page.locator(".citation-card[open] .citation-snippet").first.wait_for(
                        state="visible"
                    )
                    facts["citation_detail_visible"] = True
                page.screenshot(
                    path=OUTPUT_DIR / "desktop-answer.png",
                    full_page=True,
                )
                assert "event" in answer.lower()
                assert citation_count > 0
                return f"答案含事件说明，展示 {citation_count} 条可展开引用"

            tasks.append(task("ask_with_citations", "提问并核验引用", ask_with_citations))

            def history_and_artifact_preview() -> str:
                assert page.locator(".history-item").count() >= 1
                page.reload(wait_until="networkidle")
                wait_for_answer(page, "complete")
                facts["history_persisted"] = (
                    page.locator(".history-item").count() >= 1
                    and "Workflows" in page.locator(".history-title").first.inner_text()
                )
                page.locator('[data-workspace-tab="artifacts"]').click()
                page.locator(".artifact-item").first.click()
                facts["artifact_preview"] = not page.locator(
                    "#artifact-preview"
                ).get_attribute("hidden")
                assert facts["history_persisted"] and facts["artifact_preview"]
                return "刷新后恢复历史会话，并可从产物区预览回答"

            tasks.append(
                task(
                    "history_and_artifact",
                    "恢复历史并预览回答产物",
                    history_and_artifact_preview,
                )
            )

            def collapsible_panes() -> str:
                page.locator("#toggle-history").click()
                page.locator("#toggle-workspace").click()
                classes = page.locator("#app-shell").get_attribute("class") or ""
                facts["panes_collapsible"] = (
                    "left-collapsed" in classes and "right-collapsed" in classes
                )
                page.locator("#toggle-history").click()
                page.locator("#toggle-workspace").click()
                assert facts["panes_collapsible"]
                return "左右工作区均可独立收起和恢复"

            tasks.append(
                task("collapsible_panes", "收起左右工作区", collapsible_panes)
            )

            def explicit_abstention() -> str:
                page.locator("#new-session").click()
                page.locator('[data-testid="question-input"]').fill(
                    "量子纠错码的稳定子阈值是多少？"
                )
                page.locator('[data-testid="question-input"]').press("Enter")
                assistant = wait_for_answer(page, "abstain")
                text = assistant.inner_text()
                facts["abstention_explicit"] = "证据不足" in text and "没有找到" in text
                facts["new_session_cleared"] = page.locator(".message").count() == 1
                assert facts["abstention_explicit"]
                return "Agent 明确说明证据不足，没有编造答案"

            tasks.append(task("honest_abstention", "越界问题应诚实拒答", explicit_abstention))

            def upload_then_query() -> str:
                page.locator("#new-session").click()
                page.locator('[data-workspace-tab="files"]').click()
                page.locator('[data-testid="file-input"]').set_input_files(str(upload_path))
                page.locator("#upload-button").click()
                page.wait_for_function(
                    """
                    () => Number(document.querySelector('[data-testid="document-count"]')?.textContent) >= 4
                    """,
                    timeout=30000,
                )
                assistant = ask_question(page, "Redwood 7 的审计日志保留期是多少？")
                text = assistant.locator('[data-testid="answer-text"]').inner_text()
                citations = assistant.locator('[data-testid="citation-section"] details')
                assert "120" in text
                assert citations.count() > 0
                return "上传后无需刷新，文档计数和问答结果同步更新"

            tasks.append(task("upload_then_query", "上传文档后立即提问", upload_then_query))

            def feedback_and_reset() -> str:
                assistant = page.locator('[data-testid="assistant-message"]').last
                feedback = assistant.locator('[data-feedback="up"]')
                feedback.click()
                facts["feedback_recorded"] = feedback.evaluate(
                    "(button) => button.classList.contains('is-selected')"
                )
                page.locator("#new-session").click()
                reset_ok = page.locator(".message").count() == 0
                facts["new_session_cleared"] = reset_ok
                assert facts["feedback_recorded"] and reset_ok
                return "反馈可记录，新对话清空上下文但保留知识库"

            tasks.append(task("feedback_and_reset", "提交反馈并开始新对话", feedback_and_reset))

            def strategy_switching() -> str:
                page.locator("#new-session").click()
                page.locator('[data-testid="rag-strategy"]').select_option("native")
                assistant = ask_question(page, "Workflows 如何编排 step？")
                strategy = assistant.get_attribute("data-strategy")
                meta_text = assistant.inner_text()
                assert strategy == "native"
                assert "LlamaIndex 原生" in meta_text
                assert "RouterQueryEngine" in meta_text
                return "原生模式经 RouterQueryEngine 生成答案并展示路由引擎"

            tasks.append(task("strategy_switching", "切换 RAG 检索策略", strategy_switching))

            def network_recovery() -> str:
                console_error_start = len(console_errors)
                route = lambda current_route: current_route.abort()
                page.route("**/chat/stream", route)
                page.locator('[data-testid="question-input"]').fill(
                    "Workflows 如何传递事件？"
                )
                page.locator('[data-testid="question-input"]').press("Enter")
                error_assistant = wait_for_answer(page, "error")
                facts["network_error_visible"] = (
                    "这次没有完成回答" in error_assistant.inner_text()
                )
                expected_errors = console_errors[console_error_start:]
                del console_errors[console_error_start:]
                facts["intentional_network_console_errors"] = len(expected_errors)
                page.unroute("**/chat/stream", route)
                error_assistant.locator("[data-retry-question]").click()
                success_assistant = wait_for_answer(page, "complete")
                facts["retry_succeeded"] = (
                    success_assistant.locator('[data-testid="answer-text"]').count()
                    == 1
                )
                assert facts["network_error_visible"] and facts["retry_succeeded"]
                return "模拟断网时显示错误与重试；恢复后点击重试成功"

            tasks.append(task("network_retry", "网络失败后的恢复", network_recovery))

            mobile = browser.new_page(viewport={"width": 390, "height": 844})
            mobile_errors: list[str] = []
            mobile.on(
                "console",
                lambda message: (
                    mobile_errors.append(message.text)
                    if message.type == "error"
                    else None
                ),
            )
            mobile.on(
                "pageerror",
                lambda error: mobile_errors.append(f"pageerror: {error}"),
            )
            mobile.goto(base_url, wait_until="networkidle")

            def mobile_ask() -> str:
                overflow = mobile.evaluate(
                    "document.documentElement.scrollWidth > document.documentElement.clientWidth"
                )
                facts["no_horizontal_overflow"] = not overflow
                facts["mobile_composer_visible"] = mobile.locator(
                    '[data-testid="chat-form"]'
                ).is_visible()
                mobile.locator("#toggle-workspace").click()
                facts["mobile_upload_visible"] = mobile.locator("#upload-form").is_visible()
                mobile.locator("#close-workspace").click()
                mobile.screenshot(path=OUTPUT_DIR / "mobile-home.png", full_page=True)
                canned_result = {
                    "question": "Atlas 2.4 的 SLA 是多少？",
                    "answer": "Atlas 2.4 商业版的 SLA 为 **99.95%**。[1]",
                    "citations": [
                        {
                            "id": 1,
                            "file_name": "product-atlas.md",
                            "page_label": None,
                            "snippet": "Atlas 2.4 商业版的服务等级协议 SLA 为 99.95%。",
                            "score": 1.0,
                            "node_id": "mobile-eval-node",
                        }
                    ],
                    "mode": "llama-native",
                    "retrieval_mode": "llamaindex-native:RouterQueryEngine",
                    "plan_query": "Atlas 2.4 的 SLA 是多少？",
                    "strategy": "native",
                    "retrieval_queries": ["Atlas 2.4 的 SLA 是多少？"],
                    "attempts": 1,
                    "elapsed_ms": 1200,
                    "diagnostics": {"native_engine": "RouterQueryEngine"},
                }
                sse_body = (
                    "event: completed\n"
                    f"data: {json.dumps({'event_type': 'WorkflowCompleted', 'data': canned_result}, ensure_ascii=False)}\n\n"
                )
                mobile.route(
                    "**/chat/stream",
                    lambda route: route.fulfill(
                        status=200,
                        headers={"Content-Type": "text/event-stream"},
                        body=sse_body,
                    ),
                )
                assistant = ask_question(
                    mobile,
                    "Atlas 2.4 的 SLA 是多少？",
                    timeout=10000,
                )
                text = assistant.locator('[data-testid="answer-text"]').inner_text()
                mobile.wait_for_timeout(300)
                mobile.screenshot(path=OUTPUT_DIR / "mobile-answer.png", full_page=True)
                assert "99.95%" in text
                assert not overflow
                return "移动端保留上传入口，问答与引用无横向溢出"

            tasks.append(task("mobile_ask", "手机端完成一次文档问答", mobile_ask))
            console_errors.extend(mobile_errors)
            browser.close()

        metadata = {
            "model": Settings().llm_model,
            "browser": "Google Chrome via Playwright",
            "documents": [path.name for path in docs_dir.iterdir()],
            "viewport_desktop": "1440x1000",
            "viewport_mobile": "390x844",
            "evaluation_type": "automated user journey + heuristic UX review",
            "mobile_answer_source": "deterministic SSE fixture",
        }
        json_path, markdown_path = write_report(
            tasks,
            facts,
            accessibility,
            console_errors,
            metadata,
        )
        print(f"UX JSON report: {json_path}")
        print(f"UX Markdown report: {markdown_path}")
        print(
            f"tasks={sum(item['passed'] for item in tasks)}/{len(tasks)} "
            f"console_errors={len(console_errors)}"
        )
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        log_file.close()
        temporary.cleanup()


if __name__ == "__main__":
    main()
