# 19. The web app is a separate front end over the chat server's routes

Status: accepted, 11 December 2026. It replaces a first page built on 10 December.

## Context

The fixed question sets say what the agent does with generated questions. I also
wanted to see what it does with whatever a person types, and to be able to read
afterwards what it decided at each step and why. That needs a chat a person can use
and an audit a person can read.

The first attempt, on 10 December, was one page made with a Python interface
library (Gradio) over the service of the time. It was not good enough to judge an
agent by: replies came out as raw Markdown, a customer id had to be typed to start a
chat, and the page did not look or behave like a support chat.

## Decision

1. **Two repositories.** The Python repo holds the agent, the mock customer API and
   a chat server. The front end is a repository of its own (`chihozhwagroup-web`)
   and knows nothing of the agent: it calls the server's routes and renders what
   comes back.
2. **The server owns the contract.** Customer chat: start a session, send a message,
   read a session back, confirm or decline a waiting change. A reply is sent as
   server-sent events: a status line while the agent searches or looks something
   up, the reply's text once the turn's checks have read it, then a final event with
   any change waiting for a yes and any hand-over. Admin: a login, and read-only routes
   over the recorded conversations and the mock customers.
3. **The front end starts from an open-source template.** Next.js with the free
   TailAdmin dashboard template (MIT) and its component library, with the unused
   parts of the template removed. I did not write a design system for a case study
   about evaluation.
4. **A customer is never asked for an id.** The chat is anonymous. A customer
   becomes known to it only by passing the identity check inside the conversation
   (record 15).
5. **The audit is the reason the app exists.** The server records every turn and
   every step of it: each request to the model exactly as sent, the raw answer with
   its token counts and times, each search with its ranked pages, each tool call
   with its arguments and answer. The admin console shows the transcript beside
   that record, turn by turn, with the decision taken and the flags raised by rule
   (record 15).
6. **Everything listens on the loopback address only.** The browser calls the front
   end's own origin, which forwards `/api/*` to the server, so the admin's session
   cookie stays first-party and streaming needs no cross-origin setup. The server
   refuses a request addressed to any host name but this machine's, and so does the
   front end: the forwarding replaces the host header, so the server's check cannot
   see the browser's and the front end has to hold it too.
7. **The reply is treated as untrusted text.** It is rendered as Markdown with raw
   HTML off, no images, and links kept only when they point to the site itself.
8. **The front end can run with no back end**, on mock routes of its own, and its
   browser tests run against those mocks.

## Consequences

- The agent can be judged in something that behaves like a support chat, and every
  step behind a reply can be read. What I see there is an audit and a set of counts,
  not a rate with an interval, and it is no substitute for the fixed sets.
- Two repositories mean a contract to keep in step by hand. The mocks can drift from
  the server, and the browser tests would not notice.
- The admin sees customers' personal details. That is acceptable only because every
  customer is invented.
- Admin passwords are stored as argon2 hashes, the session is an httpOnly cookie,
  and failed logins are limited by email address. The limit is not by network
  address because behind the forwarding every client has the same one.
- There is no rate limit on the chat and no deployment. Both are out of scope: the
  app exists to be used on one machine.
- Opening the chat starts loading the model, so that it is ready by the time the
  customer has typed.
- A written protocol for open sessions (what kinds of new input, how many of each,
  how turns are marked) is drafted and not agreed, and no open session has been
  held: **pending**.

## Sources

- The server: `src/chihozhwagroup/server.py` (routes, the host check, the login),
  `appstore.py` (the record), and their tests.
- The front end: the `chihozhwagroup-web` repository, its `README.md`, `src/proxy.ts`
  (the host check) and `e2e/` (the browser tests).
- No figure in this record is a measurement.
