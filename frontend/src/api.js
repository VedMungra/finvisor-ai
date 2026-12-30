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
