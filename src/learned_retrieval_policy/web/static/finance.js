(() => {
  const byId = id => document.getElementById(id);
  const form = byId("ask"), mode = byId("mode"), question = byId("question");
  const examples = [...document.querySelectorAll(".example")];
  const output = byId("output"), progress = byId("progress");
  const space = text => text.trim().replace(/\s+/g, " ");
  function findQuote(haystack, needle) {
    const direct = haystack.indexOf(needle);
    if (direct !== -1) return [direct, needle.length];
    const tokens = space(needle).split(" ").filter(Boolean);
    if (!tokens.length) return [-1, 0];
    const escaped = tokens.map(token => token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const match = new RegExp(escaped.join("\\s+")).exec(haystack);
    return match ? [match.index, match[0].length] : [-1, 0];
  }
  const node = (tag, text, cls) => {
    const el = document.createElement(tag);
    el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  const modes = {
    guided: ["Run example", "Local retrieval with hand-selected cell rules and checked arithmetic. No external calls."],
    search: ["Find passages", "Ask your own question. Search runs locally and returns five passages without generating an answer."],
    live: ["Ask live", `Sends your question and retrieved excerpts to Gemma via OpenRouter. Paid requests use the shared $${form.dataset.cap} budget. Do not enter sensitive information.`],
  };
  const reasons = {
    missing_year: "The retrieved reconciliation has no column for the requested year.",
    missing_support: "The retrieved passages did not supply the required evidence.",
    unsupported_claim: "The verifier could not confirm the requested facts.",
    spend_cap: "The remaining demo budget cannot cover another model call.",
    ledger_busy: "The spend ledger is busy. Try again shortly.",
    provider_timeout: "The model provider timed out.",
    timeout: "The request exceeded its time limit.",
    provider_overloaded: "Too many live provider requests are already in flight. Try again shortly.",
    provider_error: "The model provider could not complete this request.",
  };

  function showResult(data) {
    const answer = byId("answer"), source = byId("source"), tabs = byId("tabs");
    const evidence = data.evidence || [];
    answer.replaceChildren();
    tabs.replaceChildren();
    function select(index, focus = false, target = null) {
      const hit = data.passages[index];
      const cited = evidence.filter(e => e.passage === index + 1);
      [...tabs.children].forEach((tab, i) => tab.setAttribute("aria-pressed", i === index));
      source.replaceChildren(node("p", `${hit.id} · similarity ${hit.score.toFixed(3)}`, "metadata"));
      if (hit.id.endsWith(":table")) {
        const scroll = node("div", "", "scroll"), table = document.createElement("table");
        scroll.tabIndex = 0;
        table.setAttribute("aria-label", `Table from passage ${index + 1}`);
        hit.text.split("\n").forEach((line, r) => {
          const tr = table.insertRow();
          for (const cell of line.split(" | ")) {
            const td = tr.insertCell();
            td.textContent = cell;
            const matches = e => e.row === r + 1 && space(e.text) === space(cell);
            if (cited.some(matches)) td.className = "cited";
            if (target && matches(target)) td.classList.add("selected");
          }
        });
        scroll.append(table);
        source.append(scroll);
      } else {
        const paragraph = document.createElement("p");
        let start = 0;
        const ranges = cited
          .map(e => [e, ...findQuote(hit.text, e.text)])
          .filter(([, offset]) => offset >= 0)
          .sort((a, b) => a[1] - b[1]);
        for (const [entry, offset, length] of ranges) {
          if (offset < start) continue;
          paragraph.append(
            hit.text.slice(start, offset),
            node("mark", hit.text.slice(offset, offset + length), target === entry ? "selected" : "")
          );
          start = offset + length;
        }
        paragraph.append(hit.text.slice(start));
        source.append(paragraph);
      }
      if (focus) {
        source.focus({preventScroll: true});
        (source.querySelector(".selected") || source.querySelector(".cited,mark") || source)
          .scrollIntoView({block: "nearest", inline: "nearest"});
      }
    }
    data.passages.forEach((hit, i) => {
      const tab = node("button", i + 1);
      tab.setAttribute("aria-label", `Passage ${i + 1}`);
      tab.onclick = () => select(i);
      tabs.append(tab);
    });
    select((evidence[0]?.passage || 1) - 1);
    if (data.status === "answered") {
      answer.append(node("div", data.mode === "guided" ? "Guided answer" : "Live answer", "eyebrow"));
      const value = typeof data.value === "number" ?
        data.value.toLocaleString("en-US", {maximumFractionDigits: 2}) : data.answer;
      answer.append(node("div", value, "number"));
      if (data.unit) answer.append(node("div", data.unit, "metadata"));
      if (data.expression) {
        const formula = data.expression.replace(/\be(\d+)\b/g, (_, n) => evidence[n-1]?.text || _);
        answer.append(node("div", `${formula} = ${value}`, "formula"));
      }
      answer.append(node("p", "Select a citation to inspect its source.", "metadata"));
      evidence.forEach((entry, i) => {
        const citation = node("button", data.requirements[entry.requirement - 1], "citation");
        const row = entry.row ? ` · row ${entry.row}` : "";
        citation.append(node("span", `e${i+1} · ${entry.text} ↗`),
          node("small", `Passage ${entry.passage}${row}`, "metadata"));
        citation.onclick = () => select(entry.passage - 1, true, entry);
        answer.append(citation);
      });
    } else if (data.status) {
      answer.append(node("h2", data.status === "error" ? "Request failed" : "No supported answer"),
        node("p", reasons[data.reason] || `Answer withheld: ${data.reason.replaceAll("_", " ")}.`));
    } else {
      answer.append(node("h2", "Closest passages"));
      data.passages.forEach((hit, i) => {
        const button = node("button", `${i+1}. ${hit.text.slice(0, 95)}…`, "citation");
        button.onclick = () => select(i, true);
        answer.append(button);
      });
    }
    byId("stats").replaceChildren(
      node("span", data.backend === "sample_hash" ? "Hash · NumPy FP32" :
        data.backend === "numpy_fp32" ? "NumPy · FP32" : "VNNI · INT8 → FP32"),
      node("span", `Encode ${data.encoding_ms.toFixed(2)} ms`),
      node("span", `Search ${data.search_ms.toFixed(2)} ms`));
    if (data.mode === "live") byId("stats").append(node("span", `Generation ${(data.answer_ms/1000).toFixed(2)} s`));
    byId("calls").hidden = !data.budget;
    if (data.budget) {
      const {cap_usd, charged_usd} = data.budget;
      byId("call-list").replaceChildren(
        node("p", `$${charged_usd.toFixed(6)} of $${cap_usd} used across this installation, including outstanding reservations.`),
        ...(data.calls || []).map(c => node("p", `${c.program} · ${c.duration_ms} ms · ${c.total_tokens ?? "—"} tokens · ${c.cost == null ? "cost unavailable" : "$" + c.cost.toFixed(7)}`))
      );
    }
    output.hidden = false;
  }

  function reset() {
    output.hidden = true;
    progress.textContent = "";
    examples.forEach(b => b.setAttribute("aria-pressed", b.dataset.question === question.value));
  }
  function configure() {
    const guided = mode.value === "guided";
    question.readOnly = guided;
    if (guided && !examples.some(b => b.dataset.question === question.value)) {
      question.value = examples[0].dataset.question;
    }
    byId("submit").textContent = modes[mode.value][0];
    byId("notice").textContent = modes[mode.value][1];
    reset();
  }
  form.onsubmit = async event => {
    event.preventDefault();
    reset();
    const text = question.value.trim();
    if (!text) {
      progress.textContent = "Enter a question first.";
      return;
    }
    const search = mode.value === "search";
    const body = search ? {question: text} : {question: text, mode: mode.value};
    for (const el of form.elements) el.disabled = true;
    progress.textContent = mode.value === "live" ? "Retrieving and checking evidence…" : "Searching reports…";
    try {
      const response = await fetch(`/v1/finance/${search ? "search" : "answer"}`, {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
      });
      if (response.status === 429) {
        progress.textContent = `Rate limit reached. Retry in ${response.headers.get("Retry-After")} seconds.`;
        return;
      }
      if (!response.ok) throw new Error();
      showResult(await response.json());
      progress.textContent = "";
    } catch {
      progress.textContent = "Could not load the result. Check the service and try again.";
    } finally {
      for (const el of form.elements) el.disabled = false;
    }
  };
  for (const button of examples) button.onclick = () => {
    question.value = button.dataset.question;
    reset();
    if (mode.value === "guided") form.requestSubmit();
  };
  mode.onchange = configure;
  question.oninput = reset;
  mode.value = "guided";
  configure();
  form.requestSubmit();
})();
