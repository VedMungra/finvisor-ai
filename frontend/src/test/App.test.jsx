import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from '../App';
import { AuthProvider } from '../AuthContext';

const USERS = {
  a: { id: 'a', username: 'Asha', email: 'asha@example.com' },
  b: { id: 'b', username: 'Bilal', email: 'bilal@example.com' },
};
const json = (body, status = 200) => new Response(JSON.stringify(body), { status });
const events = (...list) => new Response(list.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(''));
const answer = (reply) => events({ type: 'done', sources: [], unverified_citations: [], ...reply });
let routes;

beforeEach(() => {
  localStorage.clear();
  Element.prototype.scrollIntoView = () => {};
  routes = {
    'GET /documents': () => json({ documents: ['mine.pdf', 'sample.md'], deletable: ['mine.pdf'] }),
    'GET /portfolio': () => json({ tickers: [] }),
    'GET /chat-history/global': () => json({ messages: [] }),
    'POST /auth/login': (init) => {
      const user = Object.values(USERS).find((u) => u.email === JSON.parse(init.body).email);
      return json({ token: `token-${user.id}`, user });
    },
    'POST /chat/stream': () => answer({ response: 'Revenue was $5.' }),
  };
  vi.stubGlobal('fetch', vi.fn(async (url, init = {}) => {
    const route = routes[`${init.method || 'GET'} ${new URL(url).pathname}`];
    if (!route) throw new TypeError(`no route for ${url}`);
    return route(init);
  }));
});
afterEach(cleanup);

const open = () => render(<AuthProvider><App /></AuthProvider>);
async function signIn(user) {
  await userEvent.type(await screen.findByLabelText('Email'), user.email);
  await userEvent.type(screen.getByLabelText('Password'), 'password1');
  await userEvent.click(screen.getByRole('button', { name: 'Sign In' }));
  await screen.findByText(`Welcome back, ${user.username}!`);
}
async function ask(text) {
  await userEvent.type(screen.getByPlaceholderText('Type your message here...'), `${text}{Enter}`);
}
function rememberSession(user) {
  localStorage.setItem('finvisor_token', `token-${user.id}`);
  localStorage.setItem('finvisor_user', JSON.stringify(user));
}

test('the next person to sign in does not see the last conversation', async () => {
  open();
  await signIn(USERS.a);
  await ask('my salary is 42 lakh');
  await screen.findByText('Revenue was $5.');
  await userEvent.click(screen.getByRole('button', { name: 'Sign out' }));
  await signIn(USERS.b);
  expect(screen.queryByText('my salary is 42 lakh')).toBeNull();
});

test('a server that is waking up does not sign you out', async () => {
  rememberSession(USERS.a);
  routes['GET /auth/me'] = () => { throw new TypeError('Failed to fetch'); };
  open();
  await screen.findByText('Welcome back, Asha!');
  expect(localStorage.getItem('finvisor_token')).toBe('token-a');
});

test('an expired session returns to the sign-in page', async () => {
  rememberSession(USERS.a);
  routes['GET /auth/me'] = () => json({ user: USERS.a });
  routes['POST /chat/stream'] = () => json({ detail: 'Invalid or expired token.' }, 401);
  open();
  await screen.findByText('Welcome back, Asha!');
  await ask('hello');
  await screen.findByText('Sign in to your account');
});

test('validation errors are readable', async () => {
  routes['POST /auth/login'] = () => json({ detail: [{ msg: 'Value error, Invalid email format.' }] }, 422);
  open();
  await userEvent.type(await screen.findByLabelText('Email'), 'x@y');
  await userEvent.type(screen.getByLabelText('Password'), 'password1');
  await userEvent.click(screen.getByRole('button', { name: 'Sign In' }));
  expect((await screen.findByRole('alert')).textContent).toBe('Invalid email format.');
});

test('answers show their sources and flag made-up ones', async () => {
  routes['POST /chat/stream'] = () => answer({
    response: 'Sales were $119.6 billion.',
    sources: ['Total net sales 119.6', 'Services 23.1'].map((snippet) => ({ name: 'apple.pdf', page: 3, url: null, snippet })),
    unverified_citations: ['ghost.pdf'],
  });
  open();
  await signIn(USERS.a);
  await ask('sales?');
  await screen.findByText('apple.pdf, p. 3 (2 passages)');
  expect(screen.getByText(/Services 23.1/)).toBeTruthy();
  expect(screen.getByRole('note').textContent).toContain('ghost.pdf');
});

test('only your own documents can be deleted', async () => {
  open();
  await signIn(USERS.a);
  await screen.findByRole('button', { name: 'Delete mine.pdf' });
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Delete sample.md' })).toBeNull());
});

/** A stream the test feeds by hand. */
function liveStream() {
  let push;
  const body = new ReadableStream({ start: (c) => { push = c; } });
  const send = (e) => push.enqueue(new TextEncoder().encode(typeof e === 'string' ? e : `data: ${JSON.stringify(e)}\n\n`));
  return { response: () => new Response(body), send, close: () => push.close() };
}

test('the answer appears as it is written', async () => {
  const stream = liveStream();
  routes['POST /chat/stream'] = stream.response;
  open();
  await signIn(USERS.a);
  await ask('sales?');
  stream.send({ type: 'status', text: 'Searching your documents' });
  await screen.findByText('Searching your documents…');
  stream.send({ type: 'token', id: '1', text: 'Let me check' });
  await screen.findByText('Let me check');
  // A new id replaces the text; half an event waits for the rest; the chart tag stays hidden.
  stream.send({ type: 'token', id: '2', text: 'Sales were ' });
  const rest = `data: ${JSON.stringify({ type: 'token', id: '2', text: '$5. <chart>aapl_1' })}\n\n`;
  stream.send(rest.slice(0, 20));
  stream.send(`${rest.slice(20)}: still working\n\n`);
  await screen.findByText('Sales were $5.');
  expect(screen.queryByText(/Let me check|chart>/)).toBeNull();
  stream.send({ type: 'done', response: 'Sales were $5.', sources: [], unverified_citations: [] });
  stream.close();
  await waitFor(() => expect(screen.queryByRole('status')).toBeNull());
  expect(screen.getAllByText('Sales were $5.')).toHaveLength(1);
});

test.each([
  ['an error from the agent', () => events({ type: 'error', detail: 'Out of quota.' }), 'Out of quota.'],
  ['a connection that drops', () => events({ type: 'token', id: '1', text: 'Sal' }), /closed before the answer/],
])('%s is explained', async (_, reply, message) => {
  routes['POST /chat/stream'] = reply;
  open();
  await signIn(USERS.a);
  await ask('sales?');
  await screen.findByText(message);
});

test('an unreachable server is explained on the sign-in page', async () => {
  routes['POST /auth/login'] = () => { throw new TypeError('Failed to fetch'); };
  open();
  await userEvent.type(await screen.findByLabelText('Email'), 'x@example.com');
  await userEvent.type(screen.getByLabelText('Password'), 'password1');
  await userEvent.click(screen.getByRole('button', { name: 'Sign In' }));
  expect((await screen.findByRole('alert')).textContent).toContain('waking up');
});

test('your uploads and the shared samples are listed separately', async () => {
  open();
  await signIn(USERS.a);
  const mine = await screen.findByRole('region', { name: 'Your documents' });
  const samples = screen.getByRole('region', { name: 'Sample reports' });
  expect(within(mine).getByText('mine.pdf') && within(samples).getByText('sample.md')).toBeTruthy();
  expect(within(mine).queryByText('sample.md')).toBeNull();
});

test('a new account sees only the samples', async () => {
  routes['GET /documents'] = () => json({ documents: ['sample.md'], deletable: [] });
  open();
  await signIn(USERS.a);
  await screen.findByRole('region', { name: 'Sample reports' });
  expect(screen.queryByRole('region', { name: 'Your documents' })).toBeNull();
});
