import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from '../App';
import { AuthProvider } from '../AuthContext';

const USERS = {
  a: { id: 'a', username: 'Asha', email: 'asha@example.com' },
  b: { id: 'b', username: 'Bilal', email: 'bilal@example.com' },
};
const json = (body, status = 200) => new Response(JSON.stringify(body), { status });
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
    'POST /chat': () => json({ response: 'Revenue was $5.', sources: [], unverified_citations: [] }),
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
  routes['POST /chat'] = () => json({ detail: 'Invalid or expired token.' }, 401);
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
  routes['POST /chat'] = () => json({
    response: 'Sales were $119.6 billion.',
    sources: [{ name: 'apple.pdf', page: 3, url: null, snippet: 'Total net sales 119.6' }],
    unverified_citations: ['ghost.pdf'],
  });
  open();
  await signIn(USERS.a);
  await ask('sales?');
  await screen.findByText('apple.pdf, p. 3');
  expect(screen.getByRole('note').textContent).toContain('ghost.pdf');
});

test('only your own documents can be deleted', async () => {
  open();
  await signIn(USERS.a);
  await screen.findByRole('button', { name: 'Delete mine.pdf' });
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Delete sample.md' })).toBeNull());
});
