const chat = document.getElementById('chat');
const questionInput = document.getElementById('questionInput');
const sendBtn = document.getElementById('sendBtn');
const fileInput = document.getElementById('fileInput');

questionInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !sendBtn.disabled) askQuestion();
});

sendBtn.addEventListener('click', askQuestion);
fileInput.addEventListener('change', uploadFiles);

function addMsg(text, cls) {
  const div = document.createElement('div');
  div.className = `msg ${cls}`;
  div.textContent = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

// The server's explanation of a failed request. The body is not JSON if the
// server crashed, and `detail` is a list if the input was rejected.
async function errorText(res) {
  const data = await res.json().catch(() => null);
  const detail = data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail) && detail[0]?.msg) return detail.map(d => d.msg).join(' ');
  return `The server reported an error (${res.status}).`;
}

function showTyping() {
  const div = document.createElement('div');
  div.className = 'msg bot typing';
  div.id = 'typing';
  div.innerHTML = '<span></span><span></span><span></span>';
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function removeTyping() {
  const el = document.getElementById('typing');
  if (el) el.remove();
}

// File names and passages come from uploaded documents, so they are untrusted:
// build nodes and set text, never innerHTML.
function renderSources(sources) {
  const details = document.createElement('details');
  details.className = 'sources';

  const summary = document.createElement('summary');
  summary.textContent = `Sources (${sources.length})`;
  details.appendChild(summary);

  for (const s of sources) {
    const name = s.metadata?.file_name || 'unknown';
    const score = s.score != null ? ` — score: ${s.score}` : '';
    const title = document.createElement('strong');
    title.textContent = `${name}${score}`;

    const item = document.createElement('div');
    item.className = 'source-item';
    item.append(title, document.createElement('br'), s.text);
    details.appendChild(item);
  }
  return details;
}

async function uploadFiles() {
  const files = fileInput.files;
  if (!files.length) return;

  const names = Array.from(files).map(f => f.name).join(', ');
  addMsg(`Uploading: ${names}`, 'system');

  const formData = new FormData();
  for (const f of files) formData.append('files', f);

  try {
    const res = await fetch('/upload', { method: 'POST', body: formData });
    if (res.ok) {
      const data = await res.json();
      addMsg(data.message, 'system');
      for (const f of data.details || []) {
        if (f.reason) addMsg(`${f.name}: ${f.reason}`, f.status === 'failed' ? 'error' : 'system');
      }
    } else {
      addMsg(await errorText(res), 'error');
    }
  } catch {
    addMsg('Upload failed. Is the server running?', 'error');
  }

  fileInput.value = '';
}

async function askQuestion() {
  const question = questionInput.value.trim();
  if (!question) return;

  addMsg(question, 'user');
  questionInput.value = '';
  sendBtn.disabled = true;
  showTyping();

  try {
    const res = await fetch('/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    });
    removeTyping();

    if (res.ok) {
      const data = await res.json();
      const botDiv = addMsg(data.answer, 'bot');

      if (data.sources && data.sources.length) {
        botDiv.appendChild(renderSources(data.sources));
      }
    } else {
      addMsg(await errorText(res), 'error');
    }
  } catch {
    removeTyping();
    addMsg('Request failed. Is the server running?', 'error');
  }

  sendBtn.disabled = false;
  questionInput.focus();
}
