(() => {
  let currentRepoId = null;

  const PRESETS = {
    winerror: `PermissionError on Windows when BatchRunner cleans up checkpoint file

Traceback (most recent call last):
  File "app/worker.py", line 42, in run_job
    runner.execute_with_checkpoint("job_19", payload)
  File "taskflow/runner.py", line 32, in execute_with_checkpoint
    os.unlink(checkpoint_path)
PermissionError: [WinError 32] The process cannot access the file because it is being used by another process`,
    timeout: `RunnerConfig.max_batch_timeout is completely ignored by BatchRunner

When initializing \`BatchRunner(RunnerConfig(max_batch_timeout=1800))\`, spooled items still expire after 30 seconds instead of respecting \`max_batch_timeout\` passed into \`ResultSpooler\`.`,
  };

  const el = (id) => document.getElementById(id);

  function showError(msg) {
    const box = el("errorBanner");
    if (!msg) {
      box.classList.add("hidden");
      box.textContent = "";
      return;
    }
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  async function refreshStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      el("enginePill").textContent = `Engine: ${data.engine} (v${data.version})`;
      el("modelPill").textContent = data.model_available
        ? `LLM: ${data.model} (Ready)`
        : "LLM: 未配置密钥 (BM25+AST 可直接运行)";
    } catch (_err) {
      el("enginePill").textContent = "Engine: offline";
    }
  }

  async function importRepo(payload) {
    showError("");
    try {
      const res = await fetch("/api/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "导入失败");
      const repo = data.repository;
      currentRepoId = repo.id;
      const meta = el("repoMeta");
      meta.classList.remove("hidden");
      meta.textContent = `已加载: ${repo.name} (${repo.file_count} 个受检文件) — ${repo.path}`;

      const list = el("fileList");
      list.innerHTML = "";
      for (const f of repo.files.slice(0, 120)) {
        const div = document.createElement("div");
        div.className = "file-item";
        div.textContent = f;
        div.addEventListener("click", () => loadFilePreview(f, 1, 120));
        list.appendChild(div);
      }
    } catch (err) {
      showError(err.message);
    }
  }

  async function loadFilePreview(path, startLine = 1, endLine = 120) {
    if (!currentRepoId) return;
    const viewer = el("fileViewer");
    viewer.textContent = "读取中...";
    try {
      const q = new URLSearchParams({
        repository_id: currentRepoId,
        path,
        start_line: String(Math.max(1, startLine)),
        end_line: String(Math.max(startLine, endLine)),
      });
      const res = await fetch(`/api/file?${q.toString()}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "读取失败");

      viewer.innerHTML = "";
      const head = document.createElement("div");
      head.className = "muted";
      const symCount = (data.outline || []).length;
      head.textContent = `${data.path} (L${data.start_line}-L${data.end_line} / 共 ${data.total_lines} 行 · AST 符号 ${symCount} 个 · sha256=${data.sha256.slice(0, 12)}…)`;
      viewer.appendChild(head);

      const pre = document.createElement("div");
      pre.className = "code-snippet";
      for (const row of data.lines) {
        const lineDiv = document.createElement("div");
        lineDiv.className = "code-line";
        const num = document.createElement("span");
        num.className = "line-num";
        num.textContent = String(row.line);
        const code = document.createElement("span");
        code.textContent = row.text;
        lineDiv.append(num, code);
        pre.appendChild(lineDiv);
      }
      viewer.appendChild(pre);
    } catch (err) {
      viewer.textContent = err.message;
    }
  }

  function appendTraceBadge(ev) {
    const timeline = el("traceTimeline");
    const badge = document.createElement("div");
    badge.className = "trace-step";
    if (ev.type === "tool" && ev.trace) {
      const t = ev.trace;
      const argHint =
        t.args.path || t.args.name || t.args.query || t.args.path_prefix || "repo";
      badge.innerHTML = `<strong>#${t.step} ${t.tool}</strong>(${argHint}) → ${t.result_count ?? 0}`;
    } else if (ev.type === "thinking") {
      badge.innerHTML = `<strong>LLM Decide</strong> (step ${ev.step})`;
    } else if (ev.type === "compaction") {
      badge.innerHTML = `<strong>Context Folded</strong> (${ev.compactions})`;
    } else if (ev.type === "validating") {
      badge.innerHTML = `<strong>SHA-256 Grounding Check</strong>`;
    } else {
      return;
    }
    timeline.appendChild(badge);
  }

  function renderResult(res) {
    el("traceSummary").textContent = `共 ${res.trace.length} 步工具操作 · 耗时 ${res.elapsed_ms} ms · 引擎 ${res.engine}`;
    const summaryBox = el("summaryBox");
    summaryBox.textContent = res.summary;
    summaryBox.classList.remove("hidden");

    const gBadge = el("groundingBadge");
    gBadge.textContent = `${res.candidates.length} 个候选通过行级溯源校验`;
    gBadge.classList.remove("hidden");

    const container = el("candidatesContainer");
    container.innerHTML = "";
    res.candidates.forEach((cand, idx) => {
      const card = document.createElement("div");
      card.className = "candidate-card";

      const head = document.createElement("div");
      head.className = "candidate-head";

      const title = document.createElement("span");
      title.className = "candidate-title";
      title.textContent = `#${idx + 1} ${cand.path} : L${cand.start_line}–L${cand.end_line}`;
      title.addEventListener("click", () =>
        loadFilePreview(cand.path, Math.max(1, cand.start_line - 10), cand.end_line + 20)
      );
      head.appendChild(title);

      if (cand.symbol) {
        const sym = document.createElement("span");
        sym.className = "symbol-tag";
        sym.textContent = `AST: ${cand.symbol}`;
        head.appendChild(sym);
      }

      const reason = document.createElement("div");
      reason.className = "candidate-reason";
      reason.textContent = cand.reason;

      const snippet = document.createElement("div");
      snippet.className = "code-snippet";
      for (const row of cand.evidence || []) {
        const lineDiv = document.createElement("div");
        lineDiv.className = "code-line";
        const num = document.createElement("span");
        num.className = "line-num";
        num.textContent = String(row.line);
        const txt = document.createElement("span");
        txt.textContent = row.text;
        lineDiv.append(num, txt);
        snippet.appendChild(lineDiv);
      }

      card.append(head, reason, snippet);
      container.appendChild(card);
    });
  }

  async function runStreamAnalysis() {
    showError("");
    if (!currentRepoId) {
      await importRepo({ source: "sample" });
      if (!currentRepoId) return;
    }
    const issue = el("issueInput").value.trim();
    if (!issue) {
      showError("请先输入或点击右上角填入示例 Issue 描述。");
      return;
    }
    const mode = el("modeSelect").value;
    el("traceTimeline").innerHTML = "";
    el("candidatesContainer").innerHTML = "";
    el("summaryBox").classList.add("hidden");
    el("traceSummary").textContent = "正在流式执行状态机...";
    el("btnAnalyze").disabled = true;

    try {
      const response = await fetch("/api/analyze/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repository_id: currentRepoId, issue, mode }),
      });
      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.error || "请求失败");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          let eventType = "message";
          let dataStr = "";
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);
          if (eventType === "step") appendTraceBadge(payload);
          else if (eventType === "result") renderResult(payload);
          else if (eventType === "error") showError(payload.error);
        }
      }
    } catch (err) {
      showError(err.message);
    } finally {
      el("btnAnalyze").disabled = false;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    refreshStatus();
    el("btnImportSample").addEventListener("click", () => importRepo({ source: "sample" }));
    el("btnImportLocal").addEventListener("click", () => {
      const p = el("localRepoPath").value.trim();
      if (p) importRepo({ source: "local", path: p });
    });
    document.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-preset");
        if (PRESETS[key]) el("issueInput").value = PRESETS[key];
      });
    });
    el("btnAnalyze").addEventListener("click", runStreamAnalysis);
  });
})();
