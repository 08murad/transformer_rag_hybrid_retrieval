const $ = (id) => document.getElementById(id);

async function request(url, options = {}) {
  const headers = new Headers(options.headers || {});
  const apiKey = $("api-key")?.value.trim();
  if (apiKey) headers.set("X-API-Key", apiKey);
  const response = await fetch(url, { ...options, headers });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

async function loadHealth() {
  try {
    const data = await request("/health");
    const llmTag = data.llm_enabled ? ` · OpenAI (${data.llm_model})` : " · LLM Off";
    $("health").textContent =
      `${data.device.toUpperCase()} · ${data.documents} docs · ${data.chunks} chunks${llmTag}`;
  } catch (_) {
    $("health").textContent = "System unavailable";
  }
}

async function loadDocuments() {
  const container = $("documents");
  try {
    const data = await request("/api/documents");
    if (!data.documents.length) {
      container.innerHTML = '<div class="meta">No documents indexed yet.</div>';
      return;
    }
    container.replaceChildren();
    data.documents.forEach((doc) => {
      const row = document.createElement("div");
      row.className = "doc-row";
      const info = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = doc.filename;
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = `${doc.file_type.toUpperCase()} · ${doc.chunks} chunks · ${new Date(doc.ingested_at).toLocaleString()}`;
      info.append(title, meta);

      const button = document.createElement("button");
      button.textContent = "Delete";
      button.addEventListener("click", async () => {
        if (!confirm(`Delete ${doc.filename} from the index?`)) return;
        try {
          await request(`/api/documents/${doc.id}`, { method: "DELETE" });
          await loadDocuments();
          await loadHealth();
        } catch (error) {
          alert(error.message);
        }
      });
      row.append(info, button);
      container.append(row);
    });
  } catch (error) {
    container.textContent = error.message;
  }
}

function populateCMSForm(cms) {
  $("cms-brand").value = cms.brand_title || "";
  $("cms-status-en").value = cms.online_status_en || "";
  $("cms-status-bn").value = cms.online_status_bn || "";
  $("cms-notice-en").value = cms.notice_en || "";
  $("cms-notice-bn").value = cms.notice_bn || "";
  $("cms-hero-en").value = cms.hero_heading_en || "";
  $("cms-sub-en").value = cms.hero_sub_en || "";
  $("cms-hero-bn").value = cms.hero_heading_bn || "";
  $("cms-sub-bn").value = cms.hero_sub_bn || "";
  $("cms-system-prompt").value = cms.system_prompt || "";
}

async function loadCMS() {
  try {
    const data = await request("/api/cms");
    populateCMSForm(data.cms);
  } catch (error) {
    $("cms-status").textContent = error.message;
  }
}

$("cms-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = {
    brand_title: $("cms-brand").value.trim(),
    online_status_en: $("cms-status-en").value.trim(),
    online_status_bn: $("cms-status-bn").value.trim(),
    notice_en: $("cms-notice-en").value.trim(),
    notice_bn: $("cms-notice-bn").value.trim(),
    hero_heading_en: $("cms-hero-en").value.trim(),
    hero_sub_en: $("cms-sub-en").value.trim(),
    hero_heading_bn: $("cms-hero-bn").value.trim(),
    hero_sub_bn: $("cms-sub-bn").value.trim(),
    system_prompt: $("cms-system-prompt").value.trim(),
  };

  $("cms-status").textContent = "Saving CMS…";
  try {
    const res = await request("/api/cms", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    populateCMSForm(res.cms);
    $("cms-status").textContent = "Saved!";
  } catch (error) {
    $("cms-status").textContent = error.message;
  }
});

$("cms-reset").addEventListener("click", async () => {
  if (!confirm("Reset all CMS texts and system prompts to default?")) return;
  try {
    const res = await request("/api/cms/reset", { method: "POST" });
    populateCMSForm(res.cms);
    $("cms-status").textContent = "Defaults restored.";
  } catch (error) {
    $("cms-status").textContent = error.message;
  }
});

function renderAnswerBox(data) {
  let box = $("llm-answer");
  if (!box) {
    box = document.createElement("div");
    box.id = "llm-answer";
    $("results").parentNode.insertBefore(box, $("results"));
  }
  box.replaceChildren();

  if (!data.answer && !data.llm_error) {
    box.style.display = "none";
    return;
  }

  box.style.display = "block";
  box.className = data.llm_error ? "llm-answer error" : "llm-answer";

  const header = document.createElement("div");
  header.className = "llm-header";
  header.textContent = data.llm_error
    ? `OpenAI Warning (${data.llm_model || "Model"})`
    : `OpenAI Answer · ${data.llm_model || "LLM"} · KB ${data.kb_used ? "Matched" : "Bypassed"}`;

  const body = document.createElement("div");
  body.className = "llm-body";
  body.textContent = data.llm_error || data.answer;

  box.append(header, body);
}

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = $("files").files;
  if (!files.length) return;

  const formData = new FormData();
  for (const file of files) formData.append("files", file);

  const button = event.submitter;
  button.disabled = true;
  $("upload-status").textContent = `Processing ${files.length} file(s)…`;

  try {
    const data = await request("/api/ingest", { method: "POST", body: formData });
    const lines = [
      `Batch complete: ${data.summary.indexed} indexed, ${data.summary.skipped} skipped, ${data.summary.failed} failed.`,
      ...data.results.map(
        (item) =>
          `• ${item.filename}: ${item.status}${item.chunks ? ` (${item.chunks} chunks)` : ""}${item.error ? ` — ${item.error}` : ""}${item.message ? ` — ${item.message}` : ""}`
      ),
    ];
    $("upload-status").textContent = lines.join("\n");
    $("files").value = "";
    await loadDocuments();
    await loadHealth();
  } catch (error) {
    $("upload-status").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

$("search-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = $("query").value.trim();
  if (!query) return;

  const generate = $("generate-answer").checked;
  const use_kb = $("use-kb").checked;

  $("search-status").textContent = "Running hybrid retrieval & OpenAI synthesis…";
  $("results").replaceChildren();

  try {
    const data = await request("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number($("top-k").value),
        generate,
        use_kb,
      }),
    });

    $("search-status").textContent =
      `${data.results.length} matched passage(s) · KB used: ${data.kb_used}`;
    renderAnswerBox(data);

    data.results.forEach((item, index) => {
      const article = document.createElement("article");
      article.className = "result";

      const heading = document.createElement("h3");
      heading.textContent = `${index + 1}. ${item.source}`;

      const meta = document.createElement("div");
      meta.className = "meta";
      const page = item.page ? `Page ${item.page}` : "Page N/A";
      meta.textContent = `${item.file_type.toUpperCase()} · ${page} · Hybrid: ${item.hybrid_score} · Semantic: ${item.semantic_score ?? "—"} · BM25: ${item.bm25_score ?? "—"}`;

      const text = document.createElement("p");
      text.textContent = item.text;

      article.append(heading, meta, text);
      $("results").append(article);
    });
  } catch (error) {
    $("search-status").textContent = error.message;
  }
});

$("refresh-docs").addEventListener("click", loadDocuments);
loadHealth();
loadDocuments();
loadCMS();