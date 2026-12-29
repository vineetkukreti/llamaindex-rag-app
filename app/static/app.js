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
function renderSources(sources, answered) {
  const details = document.createElement('details');
  details.className = 'sources';

  const summary = document.createElement('summary');
  summary.textContent = answered
    ? `Sources (${sources.length})`
    : `Searched, but no answer found (${sources.length})`;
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
    const data = await res.json();
    if (res.ok) {
      addMsg(data.message, 'system');
      for (const f of data.details || []) {
        if (f.reason) addMsg(`${f.name}: ${f.reason}`, f.status === 'failed' ? 'error' : 'system');
      }
    } else {
      addMsg(data.detail || 'Upload failed.', 'error');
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
    const data = await res.json();

    if (res.ok) {
      const botDiv = addMsg(data.answer, 'bot');

      if (data.sources && data.sources.length) {
        botDiv.appendChild(renderSources(data.sources, data.answered));
      }
    } else {
      addMsg(data.detail || 'Something went wrong.', 'error');
    }
  } catch {
    removeTyping();
    addMsg('Request failed. Is the server running?', 'error');
  }

  sendBtn.disabled = false;
  questionInput.focus();
}
