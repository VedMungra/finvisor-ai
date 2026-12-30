// VITE_API_URL is optional (fall back to the local dev backend) and may legitimately be
// written with a trailing slash, which would otherwise produce `http://host//chat`.
export const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '');

/** Pulls a human-readable message out of a failed response. FastAPI reports errors as
 *  `{"detail": ...}`, where detail is a string for HTTPException and an array of objects for
 *  422 validation errors. Falls back to the status line so the user never sees a blank bubble. */
export async function readErrorDetail(response) {
  let detail = '';
  try {
    const body = await response.json();
    if (typeof body?.detail === 'string') {
      detail = body.detail;
    } else if (Array.isArray(body?.detail)) {
      detail = body.detail
        .map((d) => (d?.msg || JSON.stringify(d)).replace(/^Value error, /, ''))
        .join('; ');
    } else if (typeof body?.message === 'string') {
      detail = body.message;
    } else if (body?.detail) {
      detail = JSON.stringify(body.detail);
    }
  } catch {
    // Body wasn't JSON (nginx HTML error page, empty 502, ...) — fall through to the status.
  }
  return detail || `The server responded with ${response.status} ${response.statusText || 'Error'}.`;
}

/** Reads server-sent events from a response, calling onEvent with each one's JSON. Fails if the
 *  server sends nothing at all, not even a keep-alive, for `silenceMs`. */
export async function readEvents(response, onEvent, silenceMs) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    let timer;
    const silence = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('The server stopped responding. Please try again.')), silenceMs);
    });
    let chunk;
    try {
      chunk = await Promise.race([reader.read(), silence]);
    } catch (error) {
      reader.cancel().catch(() => {});
      throw error;
    } finally {
      clearTimeout(timer);
    }
    if (chunk.done) return;
    buffer += decoder.decode(chunk.value, { stream: true });
    const events = buffer.split('\n\n');
    buffer = events.pop();
    for (const event of events) {
      if (event.startsWith('data: ')) onEvent(JSON.parse(event.slice(6)));
    }
  }
}
